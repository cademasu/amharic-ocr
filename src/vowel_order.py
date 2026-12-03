"""Auxiliary CTC labels for the seven regular Ethiopic vowel orders."""

import unicodedata

import torch

from .ctc import loss


def fidel_family(char):
    """Map complete seven-order Ethiopic rows to their first code point."""
    code = ord(char)
    order = code % 8
    if not 0x1200 <= code < 0x1358 or order >= 7:
        return None
    base = code - order
    if all(unicodedata.name(chr(base + offset), "").startswith("ETHIOPIC SYLLABLE ")
           for offset in range(7)):
        return base
    return None


def order_vocabulary(characters):
    """Use IDs 1–7 for orders, 8 for unknown, and distinct IDs for other symbols."""
    mapping = {}
    next_id = 9
    for char in sorted(characters):
        family = fidel_family(char)
        if family is None:
            mapping[char] = next_id
            next_id += 1
        else:
            mapping[char] = ord(char) - family + 1
    return mapping


def order_loss(log_probs, targets, input_lengths, target_lengths):
    """Return mean auxiliary CTC and how many lines were feasible."""
    lines = targets.split(target_lengths.tolist())
    keep = [
        index for index, (line, steps) in enumerate(zip(lines, input_lengths.tolist(), strict=True))
        if len(line) + int((line[1:] == line[:-1]).sum()) <= steps
    ]
    if not keep:
        return None, 0
    selected = torch.cat([lines[index] for index in keep]).to(log_probs.device)
    return loss(log_probs[:, keep], selected, input_lengths[keep], target_lengths[keep]), len(keep)
