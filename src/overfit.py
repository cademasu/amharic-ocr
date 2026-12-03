"""Verify that the CRNN can memorize three short Fidel training lines."""

import argparse
import json
import random
import time
from pathlib import Path

import jiwer
import torch

from .ctc import beam_decode, greedy_decode, loss
from .data import FidelLines, build_vocabulary, collate_lines, read_labels, writer_split
from .model import CRNN


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/m2.pt"))
    parser.add_argument("--metrics", type=Path, default=Path("results/m2-overfit.json"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.steps < 0 or (args.steps == 0 and not args.resume) or args.lr <= 0:
        parser.error("learning rate and steps must be positive, or use --resume --steps 0 to evaluate")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    started = time.monotonic()

    train, _ = writer_split(read_labels(args.data / "train_labels.csv"))
    vocabulary = build_vocabulary(train)
    candidates = [line for line in train if 12 <= len(line.text) <= 24]
    selected = random.Random(args.seed).sample(candidates, 3)
    dataset = FidelLines(args.data / "train-clean.zip", selected, vocabulary)
    images, targets, widths, target_lengths = collate_lines([dataset[i] for i in range(len(dataset))])
    images, targets = images.to(args.device), targets.to(args.device)
    reference = [line.text for line in selected]
    config = {
        "seed": args.seed, "learning_rate": args.lr, "hidden_size": 64,
        "sample_filenames": [line.filename for line in selected],
        "train_split_seed": 42, "train_rows": len(train), "subset_rows": len(selected),
    }
    model = CRNN(len(vocabulary) + 2, config["hidden_size"]).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    first_step = 0
    history = []
    previous_duration = 0.0
    if args.resume:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if config != checkpoint["config"] or vocabulary != checkpoint["vocabulary"]:
            raise ValueError("Checkpoint configuration or vocabulary differs from this run")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        first_step = checkpoint["step"]
        history = checkpoint["history"]
        previous_duration = checkpoint.get("duration_seconds", 0.0)

    for step in range(first_step, first_step + args.steps + 1):
        log_probs, input_lengths = model(images, widths)
        ctc_loss = loss(log_probs, targets, input_lengths, target_lengths)
        if not torch.isfinite(ctc_loss):
            raise RuntimeError(f"Nonfinite loss at step {step}")
        final_step = step == first_step + args.steps
        if step % 10 == 0 or step == first_step or final_step:
            with torch.no_grad():
                prediction = greedy_decode(log_probs, input_lengths, vocabulary)
                valid = torch.arange(log_probs.shape[0])[:, None] < input_lengths
                observation = {
                    "step": step, "loss": ctc_loss.item(),
                    "cer": jiwer.cer(reference, prediction),
                    "wer": jiwer.wer(reference, prediction),
                    "nonblank_lines": sum(bool(text) for text in prediction),
                    "mean_blank_probability": log_probs[:, :, 0].exp()[valid.to(args.device)].mean().item(),
                }
            if history and history[-1]["step"] == step:
                history[-1] = observation
            else:
                history.append(observation)
            print(json.dumps(observation), flush=True)
            if prediction == reference or final_step:
                break
        optimizer.zero_grad()
        ctc_loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        if step == first_step:
            if gradient_norm <= 0:
                raise RuntimeError("First backward pass produced zero gradient")
            print(f"Initial gradient norm: {gradient_norm.item():.6f}", flush=True)
        optimizer.step()

    decoded_beam = beam_decode(log_probs, input_lengths, vocabulary)
    beam_metrics = {
        "width": 16, "cer": jiwer.cer(reference, decoded_beam),
        "wer": jiwer.wer(reference, decoded_beam),
        "exact_lines": sum(expected == decoded for expected, decoded in zip(reference, decoded_beam)),
    }
    duration = round(previous_duration + time.monotonic() - started, 2)
    if args.steps:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.checkpoint.with_suffix(args.checkpoint.suffix + ".tmp")
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
            "config": config, "vocabulary": vocabulary, "history": history,
            "duration_seconds": duration,
        }, temporary)
        temporary.replace(args.checkpoint)
    else:
        duration = previous_duration
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps({
        "experiment": "Three-line Fidel CTC overfit", "config": config, "device": args.device,
        "duration_seconds": duration,
        "checkpoint": str(args.checkpoint), "image_shape": list(images.shape),
        "ctc_shape": list(log_probs.shape), "input_lengths": input_lengths.tolist(),
        "target_lengths": target_lengths.tolist(), "history": history, "final_beam": beam_metrics,
    }, indent=2) + "\n")
    print(f"Final beam metrics: {beam_metrics}")
    for expected, greedy, beam in zip(reference, prediction, decoded_beam):
        print(f"Expected: {expected}\nGreedy:   {greedy}\nBeam:     {beam}")
    if decoded_beam != reference:
        raise SystemExit("The tiny-subset overfit check did not reach exact beam matches.")


if __name__ == "__main__":
    main()
