"""Audit frozen greedy predictions on the CTC-feasible writer holdout."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import jiwer
import rapidfuzz
from rapidfuzz.distance import Levenshtein
import torch
from torch.utils.data import DataLoader

from ..ctc import greedy_decode
from ..data import FidelLines, collate_lines, read_labels, writer_split
from ..model import CRNN
from ..vowel_order import fidel_family


def validation_predictions(data, checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    _, validation = writer_split(
        read_labels(data / "train_labels.csv"), config["validation_fraction"], config["split_seed"]
    )
    excluded = set(state["ctc_exclusions"]["validation"])
    validation = [line for line in validation if line.filename not in excluded]
    if len(validation) != config["validation_lines"]:
        raise ValueError("Validation size differs from the checkpoint configuration")
    vocabulary = state["vocabulary"]
    dataset = FidelLines(data / "train-clean.zip", validation, vocabulary, config["height"])
    loader = DataLoader(dataset, batch_size=config["batch_size"], collate_fn=collate_lines)
    model = CRNN(len(vocabulary) + 2, config["hidden_size"], config.get("order_classes", 0))
    model.load_state_dict(state["model"])
    model.eval()
    predictions = []
    with torch.inference_mode():
        for images, _, widths, _ in loader:
            log_probs, lengths = model(images, widths)
            predictions.extend(greedy_decode(log_probs, lengths, vocabulary))
    return state, validation, predictions


def project_spaces(reference, prediction):
    """Place reference spaces on the prediction using a no-space edit alignment."""
    bare_reference = reference.replace(" ", "")
    bare_prediction = prediction.replace(" ", "")
    # Each reference character maps to a preceding prediction gap. Deleted
    # reference characters in a block map to the same gap.
    gaps = {}
    for tag, src_start, src_end, dst_start, _ in Levenshtein.opcodes(bare_reference, bare_prediction):
        for index in range(src_start, src_end):
            gaps[index] = dst_start if tag == "delete" else dst_start + index - src_start
    starts = set()
    consumed = 0
    for word in reference.split():
        if consumed:
            starts.add(gaps[consumed])
        consumed += len(word)
    return "".join(
        (" " if index in starts and index else "") + char
        for index, char in enumerate(bare_prediction)
    )


def summarize(references, predictions):
    # jiwer's default CER strips leading and trailing whitespace.
    predictions = [prediction.strip() for prediction in predictions]
    char_edits = Counter()
    word_edits = Counter()
    pairs = Counter()
    order_pairs = Counter()
    boundary_counts = Counter()
    reference_spaces = sum(text.count(" ") for text in references)
    order_fixed = []
    projected = []
    for reference, prediction in zip(references, predictions, strict=True):
        corrected = list(prediction)
        for tag, src, dst in Levenshtein.editops(reference, prediction):
            first = reference[src] if tag != "insert" else ""
            second = prediction[dst] if tag != "delete" else ""
            if first == " " or second == " ":
                char_edits[f"space_{tag}"] += 1
                if first == " ":
                    boundary_counts["missing_reference_spaces"] += 1
                if second == " ":
                    boundary_counts["extra_predicted_spaces"] += 1
            elif tag == "replace":
                pairs[first, second] += 1
                family = fidel_family(first)
                if family is not None and family == fidel_family(second):
                    char_edits["same_family_replace"] += 1
                    order_pairs[first, second] += 1
                    corrected[dst] = first
                else:
                    char_edits["other_replace"] += 1
            else:
                char_edits[f"nonspace_{tag}"] += 1
        order_fixed.append("".join(corrected))
        spaced = project_spaces(reference, prediction)
        projected.append(spaced)
        boundary_counts["lines_changed_by_spacing_projection"] += spaced != prediction
        boundary_counts["lines_with_exact_glyphs_but_wrong_spacing"] += (
            reference != prediction and reference.replace(" ", "") == prediction.replace(" ", "")
        )
        word_edits.update(edit.tag for edit in Levenshtein.editops(reference.split(), prediction.split()))
    characters = jiwer.process_characters(references, predictions)
    words = jiwer.process_words(references, predictions)
    assert sum(char_edits.values()) == characters.substitutions + characters.deletions + characters.insertions
    assert sum(word_edits.values()) == words.substitutions + words.deletions + words.insertions
    return {
        "reference_characters": sum(len(text) for text in references),
        "reference_words": sum(len(text.split()) for text in references),
        "reference_spaces": reference_spaces,
        "predicted_spaces": sum(text.count(" ") for text in predictions),
        "exact_lines": sum(first == second for first, second in zip(references, predictions, strict=True)),
        "cer": characters.cer,
        "wer": words.wer,
        "character_edits": dict(char_edits),
        "word_edits": dict(word_edits),
        "boundary_counts": dict(boundary_counts),
        "without_spaces_cer": jiwer.cer(
            [text.replace(" ", "") for text in references],
            [text.replace(" ", "") for text in predictions],
        ),
        "reference_space_projection": {"cer": jiwer.cer(references, projected),
                                       "wer": jiwer.wer(references, projected)},
        "same_family_substitution_oracle": {"cer": jiwer.cer(references, order_fixed),
                                           "wer": jiwer.wer(references, order_fixed)},
        "top_substitutions": [[*pair, count] for pair, count in pairs.most_common(12)],
        "top_same_family_substitutions": [[*pair, count] for pair, count in order_pairs.most_common(12)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/m3-baseline-best.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/m3-error-analysis.json"))
    parser.add_argument("--predictions", type=Path, default=Path("data/m3-validation-greedy.jsonl"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    state, validation, predictions = validation_predictions(args.data, args.checkpoint)
    references = [line.text for line in validation]
    result = summarize(references, predictions)
    saved = state["history"][-1]["validation"]
    result.update(
        lines=len(validation), writers=len({line.writer for line in validation}),
        checkpoint=str(args.checkpoint), checkpoint_sha256=sha256(args.checkpoint.read_bytes()).hexdigest(),
        epoch=state["history"][-1]["epoch"], device="cpu", torch_version=str(torch.__version__),
        rapidfuzz_version=rapidfuzz.__version__,
        saved_cuda_cer=saved["cer"], saved_cuda_wer=saved["wer"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with args.predictions.open("w", encoding="utf-8") as stream:
        for line, prediction in zip(validation, predictions, strict=True):
            stream.write(json.dumps({
                "filename": line.filename, "writer": line.writer,
                "reference": line.text, "prediction": prediction,
            }, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
