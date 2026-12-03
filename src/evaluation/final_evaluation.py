"""Evaluate the locked M3/M4B decoder on all official Fidel handwritten test lines."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time

import torch

from .analyze_errors import summarize
from ..data import read_labels, writer_split
from .decode_experiment import (
    BEAM, LOG_GAP, TOKEN_LIMIT, CharacterTrigram, decode_line, emissions,
    evaluate, initialize_worker, transcript_overlap,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/m3-baseline-best.pt"))
    parser.add_argument("--lock", type=Path, default=Path("results/m4b-decoding.json"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    started = time.monotonic()
    torch.set_num_threads(4)
    digest = sha256(args.checkpoint.read_bytes()).hexdigest()
    lock = json.loads(args.lock.read_text())
    if (digest != lock["checkpoint_sha256"] or
            (BEAM, TOKEN_LIMIT, LOG_GAP) != (lock["beam_width"], lock["top_nonblank"], lock["frame_log_gap"])):
        parser.error("checkpoint or beam configuration differs from the validation lock")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state["history"][-1]["epoch"] != lock["checkpoint_epoch"]:
        parser.error("checkpoint epoch differs from the validation lock")
    config = state["config"]
    training, validation = writer_split(read_labels(args.data / "train_labels.csv"),
                                        config["validation_fraction"], config["split_seed"])
    exclusions = set(state["ctc_exclusions"]["train"])
    training = [line for line in training if line.filename not in exclusions]
    texts = {line.text for line in training}
    familiar = {word for text in texts for word in text.split()}
    if (len(training), len(texts), len(familiar)) != (
            lock["train_lines"], lock["unique_training_texts"], lock["training_word_types"]):
        parser.error("training text differs from the validation lock")
    vocabulary = state["vocabulary"]
    lm = CharacterTrigram(sorted(texts), vocabulary)
    test = read_labels(args.data / "test_labels.csv")
    if len(test) != 6035:
        parser.error("expected all 6,035 official handwritten test lines")
    if {line.filename for line in test} & {line.filename for line in training + validation}:
        parser.error("train and test filenames overlap")
    offsets, blank, ids, scores = emissions(
        args.data, test, state, args.data / "m5-test-emissions.npz", digest, "test-clean.zip"
    )
    print("Official test emissions ready", flush=True)
    alpha, bonus = (lock["chosen"][key] for key in ("alpha", "bonus"))
    names = ["greedy", "beam", "lm_beam", "matched_bonus_beam"]
    settings = [(0.0, 0.0), (alpha, bonus), (0.0, bonus)]
    tasks = ((blank[start:end], ids[start:end], scores[start:end], settings)
             for start, end in zip(offsets[:-1], offsets[1:], strict=True))
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                             initargs=(lm, {index: char for char, index in vocabulary.items()})) as pool:
        predictions = list(pool.map(decode_line, tasks, chunksize=8))
    references = [line.text for line in test]
    metrics = {}
    for name, decoded in zip(names, zip(*predictions), strict=True):
        decoded = list(decoded)
        basic = evaluate(references, decoded, familiar)
        detail = summarize(references, decoded)
        assert basic["cer"] == detail["cer"] and basic["wer"] == detail["wer"]
        basic.update({key: detail[key] for key in ("character_edits", "word_edits",
                                                  "top_substitutions", "top_same_family_substitutions",
                                                  "exact_lines", "without_spaces_cer")})
        metrics[name] = basic
    train_writers = {line.writer for line in training}
    validation_writers = {line.writer for line in validation}
    test_writers = {line.writer for line in test if line.writer is not None}
    cohort = Counter("training_writer" if line.writer in train_writers else
                     "validation_writer" if line.writer in validation_writers else
                     "unknown_writer" if line.writer is None else "new_writer" for line in test)
    result = {
        "dataset_revision": lock["dataset_revision"], "checkpoint_sha256": digest,
        "checkpoint_epoch": lock["checkpoint_epoch"], "alpha": alpha, "character_bonus": bonus,
        "beam_width": BEAM, "top_nonblank": TOKEN_LIMIT, "frame_log_gap": LOG_GAP,
        "training_text_lines": len(training), "unique_training_transcripts": len(texts),
        "test_lines": len(test), "test_writers_known": len(test_writers),
        "writers_in_training": len(test_writers & train_writers),
        "writers_in_validation": len(test_writers & validation_writers),
        "writer_line_counts": dict(cohort),
        "reference_characters": sum(map(len, references)),
        "reference_words": sum(len(text.split()) for text in references),
        "transcript_overlap": transcript_overlap(references, predictions, names, texts),
        "metrics": metrics, "torch": str(torch.__version__), "device": "cpu",
        "seconds": round(time.monotonic() - started, 2),
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/m5-test.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    with (args.data / "m5-test-predictions.jsonl").open("w", encoding="utf-8") as file:
        for line, decoded in zip(test, predictions, strict=True):
            file.write(json.dumps({
                "filename": line.filename, "writer": line.writer, "reference": line.text,
                **dict(zip(names, decoded, strict=True)),
            }, ensure_ascii=False) + "\n")
    print({name: (metrics[name]["cer"], metrics[name]["wer"]) for name in names})


if __name__ == "__main__":
    main()
