"""Compare frozen M3 decoders on separate tuning and evaluation writers."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import groupby
import json
from math import log
from pathlib import Path
import random
import time

import jiwer
import numpy as np
from rapidfuzz.distance import Levenshtein
import torch
from torch.utils.data import DataLoader

from ..ctc import prefix_search
from ..data import FidelLines, collate_lines, read_labels, writer_split
from ..model import CRNN

BEAM = 6
TOKEN_LIMIT = 6
LOG_GAP = 7.0
SEED = 42
GRID = ((0.0, 0.0), (0.15, 0.0), (0.15, 0.6), (0.15, 1.2),
        (0.30, 0.6), (0.30, 1.2), (0.30, 1.8), (0.50, 1.2), (0.50, 1.8))


class CharacterTrigram:
    """Interpolated add-smoothed unigram and back-off bigram/trigram."""

    def __init__(self, texts, vocabulary):
        self.bos = -1
        self.eos = len(vocabulary) + 2
        self.unigram = Counter()
        self.bigram = defaultdict(Counter)
        self.trigram = defaultdict(Counter)
        for text in texts:
            ids = [self.bos, self.bos, *(vocabulary.get(char, 1) for char in text), self.eos]
            for first, second, token in zip(ids, ids[1:], ids[2:]):
                self.unigram[token] += 1
                self.bigram[second][token] += 1
                self.trigram[first, second][token] += 1
        self.total = self.unigram.total() + len(vocabulary) + 2
        self.bigram_totals = {context: counts.total() for context, counts in self.bigram.items()}
        self.trigram_totals = {context: counts.total() for context, counts in self.trigram.items()}

    @lru_cache(maxsize=100_000)
    def log_probability(self, first, second, token):
        probability = (self.unigram[token] + 1) / self.total
        for table, totals, context in (
            (self.bigram, self.bigram_totals, second),
            (self.trigram, self.trigram_totals, (first, second)),
        ):
            if context in totals:
                probability = (table[context][token] + 10 * probability) / (totals[context] + 10)
        return log(probability)

    def score(self, prefix, token):
        first = prefix[-2] if len(prefix) > 1 else self.bos
        second = prefix[-1] if prefix else self.bos
        return self.log_probability(first, second, token)


def emissions(data, validation, state, cache, digest, archive_name="train-clean.zip"):
    """Cache only the beam candidates and blank scores for valid timesteps."""
    key = sha256((digest + json.dumps(
        [(line.filename, line.writer, line.text) for line in validation], ensure_ascii=False
    ) + f"/{TOKEN_LIMIT}/{archive_name}").encode()).hexdigest()
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if saved["key"].item() == key:
                return tuple(saved[name] for name in ("offsets", "blank", "ids", "scores"))
    config = state["config"]
    vocabulary = state["vocabulary"]
    dataset = FidelLines(data / archive_name, validation, vocabulary, config["height"])
    model = CRNN(len(vocabulary) + 2, config["hidden_size"])
    model.load_state_dict(state["model"])
    model.eval()
    offsets = [0]
    blank_parts, id_parts, score_parts = [], [], []
    with torch.inference_mode():
        for images, _, widths, _ in DataLoader(
            dataset, batch_size=config["batch_size"], collate_fn=collate_lines
        ):
            logits, lengths = model(images, widths)
            blanks = logits[:, :, 0].T
            scores, ids = logits[:, :, 1:].transpose(0, 1).topk(TOKEN_LIMIT)
            for index, length in enumerate(lengths.tolist()):
                offsets.append(offsets[-1] + length)
                blank_parts.append(blanks[index, :length].numpy())
                id_parts.append((ids[index, :length] + 1).numpy())
                score_parts.append(scores[index, :length].numpy())
    values = (np.array(offsets), np.concatenate(blank_parts),
              np.concatenate(id_parts).astype(np.int16), np.concatenate(score_parts))
    temp = cache.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez(stream, key=key, offsets=values[0], blank=values[1], ids=values[2], scores=values[3])
    temp.replace(cache)
    return values


def initialize_worker(lm, characters):
    global worker_lm, worker_characters
    worker_lm, worker_characters = lm, characters


def decode_line(task):
    blank, ids, scores, settings = task
    blank = blank.tolist()
    ids = ids.tolist()
    scores = scores.tolist()
    frames = []
    greedy = []
    for empty, candidates, values in zip(blank, ids, scores, strict=True):
        greedy.append(candidates[0] if values[0] > empty else 0)
        cutoff = max(empty, values[0]) - LOG_GAP
        frames.append((empty, {token: value for token, value in zip(candidates, values)
                              if value >= cutoff}, None))
    paths = [[token for token, _ in groupby(greedy) if token]]
    for alpha, bonus in settings:
        increment = None
        if alpha:
            increment = lambda prefix, token: alpha * worker_lm.score(prefix, token) + bonus
        elif bonus:
            increment = lambda prefix, token: bonus
        finish = (lambda prefix: alpha * worker_lm.score(prefix, worker_lm.eos)) if alpha else None
        paths.append(prefix_search(frames, BEAM, increment, finish))
    return ["".join(worker_characters.get(token, "�") for token in path) for path in paths]


def evaluate(references, predictions, familiarity):
    chars = jiwer.process_characters(references, predictions)
    words = jiwer.process_words(references, predictions)
    boundary = Counter()
    groups = {"familiar": Counter(), "unfamiliar": Counter()}
    for reference, prediction in zip(references, predictions, strict=True):
        prediction = prediction.strip()
        for tag, src, dst in Levenshtein.editops(reference, prediction):
            first = reference[src] if tag != "insert" else ""
            second = prediction[dst] if tag != "delete" else ""
            boundary["missing"] += first == " "
            boundary["extra"] += second == " "
            boundary["space_deletions"] += first == " " and tag == "delete"
            boundary["space_insertions"] += second == " " and tag == "insert"
        tokens = reference.split()
        for token in tokens:
            groups["familiar" if token in familiarity else "unfamiliar"]["reference_words"] += 1
        for tag, src, _ in Levenshtein.editops(tokens, prediction.split()):
            if tag != "insert":
                groups["familiar" if tokens[src] in familiarity else "unfamiliar"][tag] += 1
    for counts in groups.values():
        counts["reference_word_error_rate"] = (
            (counts["replace"] + counts["delete"]) / counts["reference_words"]
            if counts["reference_words"] else None
        )
    return {
        "cer": chars.cer, "wer": words.wer, "character_deletions": chars.deletions,
        "nonspace_deletions": chars.deletions - boundary["space_deletions"],
        "word_insertions": words.insertions, "boundaries": dict(boundary),
        "word_familiarity": {name: dict(counts) for name, counts in groups.items()},
    }


def transcript_overlap(references, predictions, names, training_texts):
    """Audit repeated transcription content across disjoint writer splits."""
    result = {}
    for name, seen in (("seen", True), ("unseen", False)):
        indices = [index for index, reference in enumerate(references)
                   if (reference in training_texts) == seen]
        if not indices:
            result[name] = {"lines": 0}
            continue
        selected = [references[index] for index in indices]
        split = {"lines": len(indices), "metrics": {}}
        for column, decoder in enumerate(names):
            decoded = [predictions[index][column] for index in indices]
            split["metrics"][decoder] = {"cer": jiwer.cer(selected, decoded),
                                         "wer": jiwer.wer(selected, decoded)}
        result[name] = split
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/m3-baseline-best.pt"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    torch.set_num_threads(4)
    started = time.monotonic()
    digest = sha256(args.checkpoint.read_bytes()).hexdigest()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    training, validation = writer_split(
        read_labels(args.data / "train_labels.csv"), config["validation_fraction"], config["split_seed"]
    )
    train_excluded, val_excluded = (set(state["ctc_exclusions"][key]) for key in ("train", "validation"))
    training = [line for line in training if line.filename not in train_excluded]
    validation = [line for line in validation if line.filename not in val_excluded]
    assert len(training) == config["train_lines"] and len(validation) == config["validation_lines"]
    train_writers = {line.writer for line in training}
    validation_writers = sorted({line.writer for line in validation})
    assert train_writers.isdisjoint(validation_writers)
    rng = random.Random(SEED)
    calibration_writers = set(rng.sample(validation_writers, 16))
    eligible = [i for i, line in enumerate(validation) if line.writer in calibration_writers]
    tune = sorted(rng.sample(eligible, min(len(eligible), 256)))
    assess = [i for i, line in enumerate(validation) if line.writer not in calibration_writers]
    texts = {line.text for line in training}
    vocabulary = state["vocabulary"]
    lm = CharacterTrigram(sorted(texts), vocabulary)
    familiar = {word for text in texts for word in text.split()}
    offsets, blank, ids, scores = emissions(
        args.data, validation, state, args.data / "m4b-emissions.npz", digest
    )
    print("Emissions ready", round(time.monotonic() - started, 1), flush=True)

    def run(pool, indices, settings):
        tasks = ((blank[offsets[i]:offsets[i + 1]], ids[offsets[i]:offsets[i + 1]],
                  scores[offsets[i]:offsets[i + 1]], settings) for i in indices)
        return list(pool.map(decode_line, tasks, chunksize=8))

    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                             initargs=(lm, {i: char for char, i in vocabulary.items()})) as pool:
        tuning = run(pool, tune, GRID)
        references = [validation[i].text for i in tune]
        tuning_scores = []
        for setting, predictions in zip(GRID, list(zip(*tuning))[1:], strict=True):
            tuning_scores.append({
                "alpha": setting[0], "bonus": setting[1],
                "cer": jiwer.cer(references, list(predictions)),
                "wer": jiwer.wer(references, list(predictions)),
            })
        chosen = min(tuning_scores[1:], key=lambda row: (row["wer"], row["cer"], row["alpha"], row["bonus"]))
        selected = (chosen["alpha"], chosen["bonus"])
        print("Tuning complete", json.dumps(tuning_scores), flush=True)
        settings = [(0.0, 0.0), selected]
        columns = ["greedy", "beam", "lm_beam"]
        if selected[1]:
            settings.append((0.0, selected[1]))
            columns.append("matched_bonus_beam")
        predictions = run(pool, assess, settings)

    references = [validation[i].text for i in assess]
    metrics = {name: evaluate(references, list(texts), familiar)
               for name, texts in zip(columns, zip(*predictions), strict=True)}
    audit = args.data / "m3-validation-greedy.jsonl"
    if audit.exists():
        with audit.open(encoding="utf-8") as stream:
            m3 = {row["filename"]: row["prediction"] for row in map(json.loads, stream)}
        assert all(decoded[0] == m3[validation[i].filename]
                   for i, decoded in zip(assess, predictions, strict=True))
    result = {
        "checkpoint_sha256": digest, "checkpoint_epoch": state["history"][-1]["epoch"],
        "dataset_revision": "4734c75", "torch": str(torch.__version__), "seed": SEED,
        "train_lines": len(training), "unique_training_texts": len(texts),
        "training_word_types": len(familiar), "calibration_writers": sorted(calibration_writers),
        "calibration_lines": len(tune), "evaluation_writers": len(validation_writers) - len(calibration_writers),
        "evaluation_lines": len(assess), "evaluation_lines_with_seen_transcript": sum(
            reference in texts for reference in references
        ),
        "transcript_overlap": transcript_overlap(references, predictions, columns, texts),
        "reference_characters": sum(map(len, references)),
        "reference_words": sum(len(reference.split()) for reference in references),
        "reference_spaces": sum(reference.count(" ") for reference in references),
        "beam_width": BEAM, "top_nonblank": TOKEN_LIMIT, "frame_log_gap": LOG_GAP,
        "tuning": tuning_scores, "chosen": chosen, "metrics": metrics,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/m4b-decoding.json").write_text(json.dumps(result, indent=2) + "\n")
    with (args.data / "m4b-predictions.jsonl").open("w", encoding="utf-8") as stream:
        for i, decoded in zip(assess, predictions, strict=True):
            line = validation[i]
            stream.write(json.dumps({
                "filename": line.filename, "writer": line.writer, "reference": line.text,
                **dict(zip(columns, decoded, strict=True)),
            }, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
