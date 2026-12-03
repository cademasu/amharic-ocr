"""Writer-cluster uncertainty and qualitative contrasts from frozen predictions."""

import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from statistics import median
import unicodedata
from zipfile import ZipFile

import numpy as np
from PIL import Image
from rapidfuzz.distance import Levenshtein

from .analyze_errors import fidel_family
from ..data import FidelLines, read_labels
from .final_figures import BLUE, GREY, save

DRAWS = 10000
SEED = 42


def load_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def paired_counts(rows, baseline, treatment):
    clusters = defaultdict(lambda: np.zeros((2, 3), dtype=np.int64))
    unknown_lines = 0
    for row in rows:
        if row["writer"] is None:
            unknown_lines += 1
            continue
        ref, first, second = (row[key].strip() for key in ("reference", baseline, treatment))
        for index, (ref, first, second) in enumerate(((ref, first, second),
                                                       (ref.split(), first.split(), second.split()))):
            clusters[row["writer"]][index] += (
                len(ref), Levenshtein.distance(ref, first), Levenshtein.distance(ref, second)
            )
    return np.stack([clusters[key] for key in sorted(clusters)]), unknown_lines


def bootstrap(rows, baseline, treatment):
    """Resample whole writers with pairing; retain micro-average denominators."""
    counts, unknown = paired_counts(rows, baseline, treatment)
    totals = counts.sum(axis=0)
    rng = np.random.default_rng(SEED)
    estimates = []
    for start in range(0, DRAWS, 250):
        sampled = counts[rng.integers(len(counts), size=(min(250, DRAWS - start), len(counts)))]
        sums = sampled.sum(axis=1)
        estimates.append(100 * (sums[:, :, 1] - sums[:, :, 2]) / sums[:, :, 0])
    intervals = np.percentile(np.concatenate(estimates), [2.5, 97.5], axis=0)
    metrics = {}
    for index, name in enumerate(("cer", "wer")):
        denominator, before, after = totals[index]
        paired = counts[:, index, 1] - counts[:, index, 2]
        metrics[name] = {
            "baseline_pct": 100 * before / denominator, "treatment_pct": 100 * after / denominator,
            "improvement_pp": 100 * (before - after) / denominator,
            "ci95_pp": intervals[:, index].tolist(),
            "writers_improved": int((paired > 0).sum()),
            "writers_tied": int((paired == 0).sum()), "writers_worsened": int((paired < 0).sum()),
        }
    return {"writers": len(counts), "lines": len(rows) - unknown,
            "unknown_writer_lines_excluded": unknown, **metrics}


def punctuation_sensitivity(rows):
    """Re-score frozen predictions after deleting Unicode punctuation."""
    def normalize(text):
        return " ".join("".join(char for char in text
                                if not unicodedata.category(char).startswith("P")).split())

    totals = defaultdict(lambda: np.zeros((2, 2), dtype=np.int64))
    for row in rows:
        reference = normalize(row["reference"])
        for decoder in ("greedy", "beam", "lm_beam", "matched_bonus_beam"):
            prediction = normalize(row[decoder])
            totals[decoder] += (
                (Levenshtein.distance(reference, prediction), len(reference)),
                (Levenshtein.distance(reference.split(), prediction.split()), len(reference.split())),
            )
    return {name: {metric: int(errors) / int(tokens)
                   for metric, (errors, tokens) in zip(("cer", "wer"), counts, strict=True)}
            for name, counts in totals.items()}


def error_profile(ref, pred):
    spaces = [0, 0]
    family, deleted = set(), set()
    for tag, src, dst in Levenshtein.editops(ref, pred):
        first = ref[src] if tag != "insert" else ""
        second = pred[dst] if tag != "delete" else ""
        spaces[0] += first == " "
        spaces[1] += second == " "
        if tag == "delete" and first != " ":
            deleted.add(src)
        if tag == "replace":
            row = fidel_family(first)
            if row is not None and row == fidel_family(second):
                family.add(src)
    return spaces, family, deleted


def describe(row, baseline, treatment):
    ref, before, after = (row[k].strip() for k in ("reference", baseline, treatment))
    a, b = error_profile(ref, before), error_profile(ref, after)
    exact_after = {
        op.src_start + index
        for op in Levenshtein.opcodes(ref, after) if op.tag == "equal"
        for index in range(op.src_end - op.src_start)
    }
    return {
        "filename": row["filename"], "reference": ref, "before": before, "after": after,
        "character_edits": [Levenshtein.distance(ref, text) for text in (before, after)],
        "word_edits": [Levenshtein.distance(ref.split(), text.split()) for text in (before, after)],
        "missing_spaces": [a[0][0], b[0][0]], "extra_spaces": [a[0][1], b[0][1]],
        "order_substitutions": [len(a[1]), len(b[1])],
        "persisting_order_confusions": len(a[1] & b[1]),
        "nonspace_deletions": [len(a[2]), len(b[2])],
        "corrected_orders": sorted(a[1] & exact_after),
    }


def median_case(rows, keep, index):
    eligible = [row for row in rows if keep(row)]
    changes = [row[index][1] - row[index][0] for row in eligible]
    center = median(changes)
    return min(eligible, key=lambda row: (abs(row[index][1] - row[index][0] - center),
                                          abs(len(row["reference"]) - 48), row["filename"])), len(eligible)


def examples(test, validation):
    bounded = lambda row: 24 <= len(row["reference"]) <= 62 and all(
        len(row[key]) <= 70 for key in ("before", "after"))
    test_cases = [describe(row, "beam", "lm_beam") for row in test]
    test_cases = [row for row in test_cases if bounded(row)]
    order_cases = [describe(row, "greedy", "order") for row in validation]
    order_cases = [row for row in order_cases if bounded(row)]
    definitions = [
        ("LM recovers boundaries", "test", test_cases,
         lambda r: r["missing_spaces"][1] < r["missing_spaces"][0] and r["word_edits"][1] < r["word_edits"][0],
         "word_edits"),
        ("LM leaves glyph errors", "test", test_cases,
         lambda r: r["persisting_order_confusions"] and abs(r["character_edits"][1] - r["character_edits"][0]) <= 1
         and r["character_edits"][1] / len(r["reference"]) >= .35,
         "character_edits"),
        ("LM adds an unwanted boundary", "test", test_cases,
         lambda r: r["extra_spaces"][1] > r["extra_spaces"][0] and r["word_edits"][1] > r["word_edits"][0],
         "word_edits"),
        ("Order loss repairs a glyph but drops others", "validation", order_cases,
         lambda r: r["corrected_orders"] and r["nonspace_deletions"][1] > r["nonspace_deletions"][0]
         and r["character_edits"][1] > r["character_edits"][0], "character_edits"),
    ]
    result = []
    for title, split, rows, rule, metric in definitions:
        case, eligible = median_case(rows, rule, metric)
        result.append({"title": title, "split": split, "eligible": eligible, **case})
    return result


def plot_examples(rows, font_path):
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    fig = plt.figure(figsize=(10.3, 8.7))
    font = FontProperties(fname=font_path)
    layout = fig.add_gridspec(4, 1, left=.045, right=.98, top=.985, bottom=.06, hspace=.32)
    for split, archive_name, labels in (
        ("test", "test-clean.zip", "test_labels.csv"),
        ("validation", "train-clean.zip", "train_labels.csv"),
    ):
        selected = [(i, row) for i, row in enumerate(rows) if row["split"] == split]
        wanted = {r["filename"] for _, r in selected}
        sample = [line for line in read_labels(Path("data") / labels) if line.filename in wanted]
        dataset = FidelLines(Path("data") / archive_name, sample, {})
        with ZipFile(dataset.archive) as archive:
            for index, row in selected:
                ax = fig.add_subplot(layout[index])
                ax.axis("off")
                ax.text(0, .98, row["title"], va="top", color=BLUE, weight="bold", size=11)
                first, second = row["character_edits"]
                ax.text(1, .98, f"{split.title()} · {first} → {second} character edits",
                        va="top", ha="right", color=GREY, size=8)
                with Image.open(BytesIO(archive.read(dataset.members[row["filename"]]))) as image:
                    image = image.convert("L")
                    image.thumbnail((1500, 160))
                    panel = ax.inset_axes([.15, .56, min(.83, .05 * image.width / image.height), .25])
                    panel.imshow(image, cmap="gray", vmin=0, vmax=255, aspect="equal")
                    panel.axis("off")
                labels = ("Plain beam", "Beam + LM") if split == "test" else ("M3 greedy", "M4 greedy")
                for y, label, key in zip((.42, .24, .06), ("Reference", *labels),
                                          ("reference", "before", "after"), strict=True):
                    ax.text(0, y, label, va="center", color=GREY, weight="bold", size=8)
                    ax.text(.15, y, row[key], va="center", fontproperties=font, size=10)
    fig.text(.045, .02, "Fidel (Upanzi Network). Images CC BY 4.0, resized. Reference text CC BY-NC-SA 4.0.",
             color=GREY, size=7)
    save(fig, Path("data/m5-paired-examples"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ethiopic-font", default="/System/Library/Fonts/Supplemental/KefaIII.ttf")
    args = parser.parse_args()
    test = load_rows("data/m5-test-predictions.jsonl")
    validation = load_rows("data/m4b-predictions.jsonl")
    order = {row["filename"]: row for row in load_rows("data/m4-validation-greedy.jsonl")}
    for row in validation:
        other = order[row["filename"]]
        assert (row["writer"], row["reference"]) == (other["writer"], other["reference"])
        row["order"] = other["prediction"]
    analysis = {
        "draws": DRAWS, "seed": SEED, "estimate": "paired micro error-rate reduction, percentage points",
        "test_plain_beam_to_lm": bootstrap(test, "beam", "lm_beam"),
        "test_length_bonus_control_to_lm": bootstrap(test, "matched_bonus_beam", "lm_beam"),
        "validation_plain_beam_to_lm": bootstrap(validation, "beam", "lm_beam"),
        "validation_m3_to_vowel_order": bootstrap(validation, "greedy", "order"),
        "test_punctuation_stripped_sensitivity": punctuation_sensitivity(test),
    }
    Path("results/m5-paired-analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")
    qualitative = examples(test, validation)
    Path("data/m5-paired-examples.json").write_text(json.dumps(qualitative, ensure_ascii=False, indent=2) + "\n")
    plot_examples(qualitative, args.ethiopic_font)


if __name__ == "__main__":
    main()
