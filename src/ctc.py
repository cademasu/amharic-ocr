"""CTC alignment validation and greedy decoding."""

from itertools import groupby
from math import exp, log1p

import torch
from torch import nn


def loss(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
) -> torch.Tensor:
    if input_lengths.shape != (log_probs.shape[1],) or target_lengths.shape != input_lengths.shape:
        raise ValueError("Expected one input length and target length per batch item")
    if targets.ndim != 1 or targets.numel() != int(target_lengths.sum()):
        raise ValueError("Expected concatenated targets matching the target lengths")
    if (target_lengths < 1).any() or (input_lengths < 1).any() or (input_lengths > log_probs.shape[0]).any():
        raise ValueError("Invalid CTC target or input lengths")
    if (targets <= 0).any() or (targets >= log_probs.shape[-1]).any():
        raise ValueError("CTC targets must contain valid nonblank class IDs")
    for index, (target, steps) in enumerate(zip(targets.split(target_lengths.tolist()), input_lengths)):
        repeats = (target[1:] == target[:-1]).sum().item()
        if target.numel() + repeats > steps:
            raise ValueError(f"CTC alignment is impossible for batch item {index}")
    return nn.functional.ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0)


def greedy_decode(
    log_probs: torch.Tensor, input_lengths: torch.Tensor, vocabulary: dict[str, int],
) -> list[str]:
    characters = {index: char for char, index in vocabulary.items()}
    paths = log_probs.argmax(dim=-1).T.cpu().tolist()
    return [
        "".join(characters.get(index, "�") for index, _ in groupby(path[:length]) if index != 0)
        for path, length in zip(paths, input_lengths.tolist())
    ]


def _log_add(first: float, second: float) -> float:
    high, low = max(first, second), min(first, second)
    return high if low == -float("inf") else high + log1p(exp(low - high))


def prefix_search(frames, beam_width, increment=None, end_score=None):
    """Sum CTC path mass and optionally score new collapsed tokens.

    Each frame supplies a blank log probability, candidate label scores,
    and optionally the dense scores for retaining a prefix's final label.
    """
    missing = (-float("inf"), -float("inf"), 0.0)
    beam = {(): (0.0, missing[1], 0.0)}
    for blank, top_labels, dense in frames:
        next_beam = {}
        for prefix, (ends_blank, ends_label, prior) in beam.items():
            total = _log_add(ends_blank, ends_label)
            old_blank, old_label, _ = next_beam.get(prefix, missing)
            next_beam[prefix] = (_log_add(old_blank, total + blank), old_label, prior)
            labels = top_labels
            last = prefix[-1] if prefix else 0
            if dense is not None and last and last not in labels:
                labels = {**labels, last: dense[last]}
            for index, score in labels.items():
                repeated = last == index
                if repeated:
                    old_blank, old_label, _ = next_beam[prefix]
                    next_beam[prefix] = (old_blank, _log_add(old_label, ends_label + score), prior)
                source = ends_blank if repeated else total
                if source == missing[1]:
                    continue
                extended = (*prefix, index)
                old_blank, old_label, extended_prior = next_beam.get(extended, missing)
                if increment is not None and extended not in next_beam:
                    extended_prior = prior + increment(prefix, index)
                next_beam[extended] = (old_blank, _log_add(old_label, source + score), extended_prior)
        ranked = sorted(next_beam, key=lambda key: _prefix_score(next_beam[key]), reverse=True)
        beam = {prefix: next_beam[prefix] for prefix in ranked[:beam_width]}
    if end_score is not None:
        return max(beam, key=lambda prefix: _prefix_score(beam[prefix]) + end_score(prefix))
    return next(iter(beam))


def _prefix_score(state):
    blank, label, prior = state
    return _log_add(blank, label) + prior


def beam_decode(
    log_probs: torch.Tensor,
    input_lengths: torch.Tensor,
    vocabulary: dict[str, int],
    beam_width: int = 16,
) -> list[str]:
    """Approximate the most likely transcript by summing CTC paths per prefix."""
    if beam_width < 1:
        raise ValueError("Beam width must be positive")
    characters = {index: char for char, index in vocabulary.items()}
    predictions = []
    for frames, length in zip(log_probs.detach().transpose(0, 1).cpu(), input_lengths.tolist()):
        frames = frames[:length]
        candidates = frames[:, 1:].topk(min(beam_width, frames.shape[-1] - 1))
        rows = (
            (frame[0], {index + 1: score for index, score in zip(ids, scores)}, frame)
            for frame, scores, ids in zip(frames.tolist(), candidates.values.tolist(), candidates.indices.tolist())
        )
        result = prefix_search(rows, beam_width)
        predictions.append("".join(characters.get(index, "�") for index in result))
    return predictions
