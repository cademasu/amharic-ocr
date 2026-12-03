"""Audit the Fidel release and render reproducible training/validation samples."""

import argparse
import base64
import html
import io
import json
import random
from pathlib import Path

from torchvision.transforms.functional import to_pil_image

from .data import FidelLines, build_vocabulary, collate_lines, read_labels, writer_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--height", type=int, default=32)
    args = parser.parse_args()

    official_train = read_labels(args.data / "train_labels.csv")
    official_test = read_labels(args.data / "test_labels.csv")
    train, validation = writer_split(official_train, args.validation_fraction, args.seed)
    vocabulary = build_vocabulary(train)
    train_writers = {line.writer for line in train}
    validation_writers = {line.writer for line in validation}
    test_writers = {line.writer for line in official_test if line.writer is not None}
    if train_writers & validation_writers:
        raise ValueError("Training and validation writers overlap")
    stats = {
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "official_train_rows": len(official_train),
        "official_test_rows": len(official_test),
        "official_train_unknown_writer_rows": len(official_train) - len(train) - len(validation),
        "official_test_unknown_writer_rows": sum(line.writer is None for line in official_test),
        "official_train_known_writers": len(train_writers | validation_writers),
        "official_test_known_writers": len(test_writers),
        "official_writer_overlap": len((train_writers | validation_writers) & test_writers),
        "official_filename_overlap": len(
            {line.filename for line in official_train} & {line.filename for line in official_test}
        ),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "train_writers": len(train_writers),
        "validation_writers": len(validation_writers),
        "train_characters": len(vocabulary),
        "validation_unknown_characters": sum(
            char not in vocabulary for line in validation for char in line.text
        ),
    }
    print(json.dumps(stats, indent=2), flush=True)

    train_zip = args.data / "train-clean.zip"
    FidelLines(train_zip, official_train, vocabulary, args.height)
    FidelLines(args.data / "test-clean.zip", official_test, vocabulary, args.height)
    rng = random.Random(args.seed)
    figures = []
    for name, lines in (("Training", train), ("Validation", validation)):
        indices = rng.sample(range(len(lines)), min(3, len(lines)))
        selection = [lines[index] for index in indices]
        dataset = FidelLines(train_zip, selection, vocabulary, args.height)
        samples = [dataset[index] for index in range(len(dataset))]
        images, targets, widths, lengths = collate_lines(samples)
        if images.shape != (len(samples), 1, args.height, int(widths.max())):
            raise ValueError(f"Unexpected image batch shape: {tuple(images.shape)}")
        if targets.shape != (int(lengths.sum()),) or (targets == 0).any():
            raise ValueError("Unexpected target batch")
        print(f"{name}: images={tuple(images.shape)} widths={widths.tolist()} lengths={lengths.tolist()}")
        figures.append(f"<h2>{name}</h2>")
        for line, (image, _) in zip(selection, samples):
            png = io.BytesIO()
            to_pil_image(image).save(png, format="PNG")
            encoded = base64.b64encode(png.getvalue()).decode("ascii")
            figures.append(
                f'<figure><img src="data:image/png;base64,{encoded}" alt="Handwritten line">'
                f"<figcaption>{html.escape(line.filename)}<br>"
                f'<span lang="am">{html.escape(line.text)}</span></figcaption></figure>'
            )
    gallery = args.data / "m1-samples.html"
    gallery.write_text(
        '<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>Fidel samples</title>'
        '<style>img{max-width:100%;height:auto}figure{margin:1.5rem 0}</style>'
        "<h1>Fidel handwritten samples</h1>" + "\n".join(figures) + "</html>",
        encoding="utf-8",
    )
    print(f"Sample gallery: {gallery}")


if __name__ == "__main__":
    main()
