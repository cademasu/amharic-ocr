"""Build report and poster figures from completed experiment artifacts."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import jiwer
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
from PIL import Image
from rapidfuzz.distance import Levenshtein

from ..data import FidelLines, read_labels


BLUE, ORANGE, GREEN, GREY = "#174a7e", "#a94b1d", "#22725a", "#435465"
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def read(path):
    return json.loads(Path(path).read_text())


def save(fig, out):
    for extension in (".pdf", ".png"):
        fig.savefig(out.with_suffix(extension), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def learning_curves(out):
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.65), layout="constrained")
    for name, color, marker, file in (
        ("M3 · CTC", BLUE, "o", "m3-baseline"),
        ("M4 · Vowel order", ORANGE, "s", "m4-vowel-order"),
        ("M4C · Attention", GREEN, "^", "m4c-attention"),
    ):
        history = read(f"results/{file}.json")["history"]
        epochs = [epoch["epoch"] for epoch in history]
        for axis, metric, title in zip(axes, ("loss", "cer", "wer"),
                                       ("CTC loss", "CER (%)", "WER (%)"), strict=True):
            scale = 1 if metric == "loss" else 100
            axis.plot(epochs, [scale * epoch["validation"][metric] for epoch in history],
                      label=name, color=color, marker=marker, markersize=3, linewidth=1.5)
            if metric == "loss":
                axis.plot(epochs, [epoch["train"]["loss"] for epoch in history],
                          color=color, linewidth=1, linestyle=":", alpha=.75)
            axis.set(xlabel="Epoch", ylabel=title, xticks=[1, 3, 5, 7, 10])
            axis.grid(axis="y", color="#e5e9ee", linewidth=.7)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False)
    axes[0].text(.98, .98, "Solid: validation\nDotted: training", transform=axes[0].transAxes,
                 ha="right", va="top", fontsize=7, color=GREY)
    save(fig, out)


def architecture(out):
    fig, ax = plt.subplots(figsize=(10.3, 3.3))
    ax.set(xlim=(0, 10.3), ylim=(0, 3.3))
    ax.axis("off")

    def box(x, y, w, h, text, color=BLUE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.035,rounding_size=.08",
                                    facecolor="white", edgecolor=color, linewidth=1.4))
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", color=color, fontsize=9)

    def arrow(start, end, color=GREY, dotted=False):
        ax.annotate("", xy=end, xytext=start, arrowprops={
            "arrowstyle": "->", "color": color, "linewidth": 1.3,
            "linestyle": "--" if dotted else "-",
        })

    box(.1, 1.43, 1.48, .62, "Grayscale line\n32 px high")
    box(1.94, 1.43, 1.25, .62, "Two-layer\nCNN")
    box(3.55, 1.43, 1.37, .62, "BiLSTM\n64 per direction")
    box(5.36, 1.43, 1.58, .62, "Character head\nCTC")
    box(7.34, 1.43, 2.82, .62, "M4B · CTC prefix beam\n+ training-text character trigram", GREEN)
    box(5.36, 2.49, 2.92, .55, "M4 · Vowel-order CTC loss", ORANGE)
    box(5.36, .43, 3.19, .55, "M4C · GRU + masked attention loss", ORANGE)
    for a, b in ((1.58, 1.94), (3.19, 3.55), (4.92, 5.36), (6.94, 7.34)):
        arrow((a, 1.74), (b, 1.74))
    arrow((4.79, 2.05), (5.36, 2.76), ORANGE, True)
    arrow((4.79, 1.43), (5.36, .71), ORANGE, True)
    ax.text(.1, 3.08, "Shared visual recognizer", color=BLUE, weight="bold", fontsize=11)
    ax.text(.1, .08, "Dashed paths are training objectives in separate experiments. M4B reuses the frozen M3 checkpoint.",
            color=GREY, fontsize=8)
    save(fig, out)


def validation_comparison():
    prior = read("results/m4c-comparison.json")
    lock = read("results/m4b-decoding.json")
    calibration = set(lock["calibration_writers"])
    rows = [json.loads(line) for line in Path("data/m4-validation-greedy.jsonl").read_text().splitlines()]
    assessment = [row for row in rows if row["writer"] not in calibration]
    references = [row["reference"] for row in assessment]
    predictions = [row["prediction"] for row in assessment]
    assert len(assessment) == lock["evaluation_lines"] == prior["sample_count"]
    assert sum(map(len, references)) == lock["reference_characters"]
    assert sum(len(text.split()) for text in references) == lock["reference_words"]
    result = dict(prior["metrics"])
    result["m4_order_greedy"] = {"cer": jiwer.cer(references, predictions),
                                 "wer": jiwer.wer(references, predictions)}
    result["cohort"] = {"lines": len(assessment), "writers": len({row["writer"] for row in assessment})}
    Path("results/m5-validation-comparison.json").write_text(json.dumps(result, indent=2) + "\n")


def tables(out):
    official = read("results/m5-test.json")["metrics"]
    shared = read("results/m5-validation-comparison.json")
    test = [("M3 greedy", official["greedy"]), ("M3 plain beam", official["beam"]),
            ("M3 beam + length bonus", official["matched_bonus_beam"]),
            ("M3 + trigram (M4B)", official["lm_beam"])]
    validation = [(label, shared[key]) for label, key in (
        ("M3 greedy", "m3_greedy"), ("M4 vowel-order CTC", "m4_order_greedy"),
        ("M4B trigram + beam", "m4b_lm_beam"), ("M4C hybrid CTC", "m4c_ctc_greedy"),
        ("M4C attention readout", "m4c_attention_greedy"),
    )]
    output = ["% Requires booktabs. Percentages use the same lines within each table."]
    for label, caption, items in (
        ("tab:m5-test", "Official Fidel handwritten test set (6,035 lines, overlapping writers).", test),
        ("tab:m5-val", "Writer-disjoint validation comparison (5,334 lines from 66 writers).", validation),
    ):
        output.extend([r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
                       r"\begin{tabular}{lrr}", r"\toprule",
                       r"System & CER (\%) & WER (\%) \\", r"\midrule"])
        output.extend(f"{name} & {100 * row['cer']:.2f} & {100 * row['wer']:.2f} " + r"\\"
                      for name, row in items)
        output.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    out.write_text("\n".join(output).rstrip() + "\n", encoding="utf-8")


def qualitative(out, font_path):
    predictions = [json.loads(line) for line in Path("data/m5-test-predictions.jsonl").read_text().splitlines()]
    candidates = []
    for row in predictions:
        ref, pred, greedy = (row[k].strip() for k in ("reference", "lm_beam", "greedy"))
        if 16 <= len(ref) <= 58 and max(len(pred), len(greedy)) <= 72:
            candidates.append((row, Levenshtein.distance(ref, pred), Levenshtein.distance(ref, greedy)))
    # Choose one clear example per outcome, using edit counts and filename ties.
    best = min((v for v in candidates if v[1] < v[2]),
               key=lambda v: (v[1] / len(v[0]["reference"]), -v[2], v[0]["filename"]))
    gain = min((v for v in candidates if v[1] < v[2] and v != best),
               key=lambda v: (v[1]-v[2], v[1], v[0]["filename"]))
    loss = min((v for v in candidates if v[1] > v[2]), key=lambda v: (v[2]-v[1], v[0]["filename"]))
    hard_candidates = sorted((v for v in candidates if v[1] >= 12 and v[2] >= 12 and v != loss),
                             key=lambda v: (-min(v[1], v[2]), v[0]["filename"]))[:40]
    hard_names = {row["filename"] for row, _, _ in hard_candidates}
    labels = read_labels(Path("data/test_labels.csv"))
    archive_path = Path("data/test-clean.zip")
    hard_dataset = FidelLines(archive_path, [line for line in labels if line.filename in hard_names], {})
    with ZipFile(archive_path) as archive:
        for hard in hard_candidates:
            with Image.open(BytesIO(archive.read(hard_dataset.members[hard[0]["filename"]]))) as image:
                histogram = image.convert("L").histogram()
                if sum(histogram[:180]) / (image.width * image.height) >= .015:
                    break
        else:
            raise ValueError("No hard candidate has visible handwriting")
    rows = [best, gain, loss, hard]
    panel_names = ["Low-error recovery", "Large edit reduction", "Language model regression", "Hard for both decoders"]
    wanted = {item[0]["filename"] for item in rows}
    lines = [line for line in labels if line.filename in wanted]
    dataset = FidelLines(archive_path, lines, {})
    font = FontProperties(fname=font_path)
    fig = plt.figure(figsize=(10.3, 8.25))
    layout = fig.add_gridspec(4, 2, width_ratios=(.10, .90), left=.04, right=.98, top=.985, bottom=.056, hspace=.36)
    with ZipFile(dataset.archive) as archive:
        for index, ((row, lm_edits, greedy_edits), panel) in enumerate(zip(rows, panel_names, strict=True)):
            ax = fig.add_subplot(layout[index, :])
            ax.set(xlim=(0, 1), ylim=(0, 1))
            ax.axis("off")
            ax.text(0, .98, panel, size=11, weight="bold", color=BLUE, va="top")
            ax.text(1, .98, f"Greedy {greedy_edits} edits  ·  LM {lm_edits} edits",
                    size=8, color=GREY, ha="right", va="top")
            with Image.open(BytesIO(archive.read(dataset.members[row["filename"]]))) as image:
                image = image.convert("L")
                image.thumbnail((1500, 160))
                ratio = image.width / image.height
                image_axis = ax.inset_axes([.13, .57, min(.85, .045 * ratio), .23])
                image_axis.imshow(image, cmap="gray", vmin=0, vmax=255, aspect="equal")
                image_axis.axis("off")
            for y, label, key in ((.43, "Reference", "reference"), (.25, "Greedy", "greedy"), (.07, "CTC + LM", "lm_beam")):
                ax.text(0, y, label, va="center", color=GREY, weight="bold", size=8)
                ax.text(.13, y, row[key].strip(), va="center", fontproperties=font, size=10)
    fig.text(.04, .018, "Source: Fidel (Upanzi Network). Images CC BY 4.0; reference text CC BY-NC-SA 4.0. Images resized.",
             color=GREY, fontsize=7)
    save(fig, out)
    return [{"outcome": name, "filename": row["filename"], "greedy_edits": g, "lm_edits": lm}
            for name, (row, lm, g) in zip(panel_names, rows, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ethiopic-font", default="/System/Library/Fonts/Supplemental/KefaIII.ttf")
    args = parser.parse_args()
    output = Path("results/final")
    output.mkdir(exist_ok=True)
    validation_comparison()
    learning_curves(output / "learning-curves")
    architecture(output / "architecture")
    tables(output / "tables.tex")
    examples = qualitative(Path("data/m5-qualitative"), args.ethiopic_font)
    (output / "qualitative-selection.json").write_text(json.dumps(examples, indent=2) + "\n")


if __name__ == "__main__":
    main()
