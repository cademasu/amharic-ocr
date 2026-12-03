"""Fidel handwritten labels, writer splitting, and image tensors."""

import csv
import os
import random
import unicodedata
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor


@dataclass(frozen=True)
class Line:
    filename: str
    text: str
    writer: str | None


def read_labels(path: Path) -> list[Line]:
    """Read handwritten rows and normalize Unicode and whitespace."""
    lines = []
    filenames = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["type"].strip().lower() != "handwritten":
                continue
            filename = row["image_filename"].strip()
            text = unicodedata.normalize("NFC", row["line_text"])
            text = " ".join(text.split())
            writer = row["writer"].strip()
            if not filename or filename in filenames or not text:
                raise ValueError(f"Empty text or invalid filename in {path}: {filename!r}")
            filenames.add(filename)
            lines.append(Line(filename, text, None if writer.lower() in {"", "unknown"} else writer))
    if not lines:
        raise ValueError(f"No handwritten labels in {path}")
    return lines


def writer_split(
    lines: list[Line], validation_fraction: float = 0.2, seed: int = 42
) -> tuple[list[Line], list[Line]]:
    """Split known writers reproducibly and exclude rows with unknown provenance."""
    writers = sorted({line.writer for line in lines if line.writer is not None})
    if not 0 < validation_fraction < 1 or len(writers) < 2:
        raise ValueError("Need a fraction between 0 and 1 and at least two known writers")
    random.Random(seed).shuffle(writers)
    count = min(len(writers) - 1, max(1, round(len(writers) * validation_fraction)))
    validation_writers = set(writers[:count])
    train = [line for line in lines if line.writer is not None and line.writer not in validation_writers]
    validation = [line for line in lines if line.writer in validation_writers]
    return train, validation


def build_vocabulary(train: list[Line]) -> dict[str, int]:
    """Reserve 0 for CTC blank and 1 for characters unseen during training."""
    characters = sorted({character for line in train for character in line.text})
    return {character: index for index, character in enumerate(characters, start=2)}


def resized_width(image: Image.Image, height: int) -> int:
    return max(1, round(image.width * height / image.height))


class FidelLines(torch.utils.data.Dataset):
    """Read variable-width grayscale images directly from an official ZIP archive."""

    def __init__(self, archive: Path, lines: list[Line], vocabulary: dict[str, int], height: int = 32):
        if height < 1:
            raise ValueError("Image height must be positive")
        self.archive = archive
        self.lines = lines
        self.vocabulary = vocabulary
        self.height = height
        self._images = None
        self._pid = None
        self.members = {}
        wanted = {line.filename for line in lines}
        with ZipFile(archive) as images:
            for member in images.namelist():
                filename = PurePosixPath(member).name
                if member.endswith("/") or filename not in wanted:
                    continue
                if filename in self.members:
                    raise ValueError(f"Ambiguous image filename in {archive}: {filename}")
                self.members[filename] = member
        missing = wanted - self.members.keys()
        if missing:
            raise ValueError(f"{len(missing)} missing images in {archive}, e.g. {min(missing)}")

    def __len__(self) -> int:
        return len(self.lines)

    def __getstate__(self) -> dict:
        return {**self.__dict__, "_images": None, "_pid": None}

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        line = self.lines[index]
        # Each DataLoader worker opens its own archive handle on first use.
        pid = os.getpid()
        if self._images is None or self._pid != pid:
            if self._images is not None:
                self._images.close()
            self._images = ZipFile(self.archive)
            self._pid = pid
        with self._images.open(self.members[line.filename]) as stream, Image.open(stream) as image:
            width = resized_width(image, self.height)
            resized = image.convert("L").resize((width, self.height), Image.Resampling.BILINEAR)
        pixels = pil_to_tensor(resized).float().div_(255)
        targets = torch.tensor([self.vocabulary.get(char, 1) for char in line.text], dtype=torch.long)
        return pixels, targets


def collate_lines(
    samples: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return padded images, flat targets, pixel widths, and target lengths."""
    images, targets = zip(*samples)
    widths = torch.tensor([image.shape[-1] for image in images])
    padded = images[0].new_ones((len(images), *images[0].shape[:-1], int(widths.max())))
    for index, image in enumerate(images):
        padded[index, :, :, : image.shape[-1]] = image
    lengths = torch.tensor([target.numel() for target in targets])
    return padded, torch.cat(targets), widths, lengths
