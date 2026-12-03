"""Train a Fidel CRNN baseline and evaluate the writer-disjoint validation split."""

import argparse
import json
import math
import random
import time
from pathlib import Path
from zipfile import ZipFile

import jiwer
import torch
from PIL import Image
from torch.utils.data import DataLoader

from .ctc import greedy_decode, loss
from .data import FidelLines, build_vocabulary, collate_lines, read_labels, resized_width, writer_split
from .model import CRNN, time_steps
from .vowel_order import order_loss, order_vocabulary


def run_epoch(model, loader, device, optimizer=None, order_ids=None, order_weight=0.0, attention_weight=0.0):
    model.train(optimizer is not None)
    total_loss = 0.0
    example_count = 0
    predictions = []
    auxiliary_loss = 0.0
    auxiliary_lines = 0
    attention_total = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for images, targets, widths, target_lengths in loader:
            if attention_weight:
                log_probs, input_lengths, attention = model.forward_with_attention(
                    images.to(device), widths, targets, target_lengths
                )
            elif optimizer is not None and order_ids is not None:
                log_probs, input_lengths, orders = model.forward_with_orders(images.to(device), widths)
            else:
                log_probs, input_lengths = model(images.to(device), widths)
            value = loss(log_probs, targets.to(device), input_lengths, target_lengths)
            objective = value
            if attention_weight:
                objective = value + attention_weight * attention
                attention_total += attention.item() * len(images)
            if optimizer is not None and order_ids is not None:
                extra, count = order_loss(orders, order_ids[targets], input_lengths, target_lengths)
                if extra is not None:
                    objective = value + order_weight * extra
                    auxiliary_loss += extra.item() * count
                    auxiliary_lines += count
            if not torch.isfinite(objective):
                raise RuntimeError("Nonfinite CTC loss")
            if optimizer is None:
                predictions.extend(greedy_decode(log_probs, input_lengths, loader.dataset.vocabulary))
            else:
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
                optimizer.step()
            example_count += len(images)
            total_loss += value.item() * len(images)
    metrics = {"loss": total_loss / example_count}
    if attention_weight:
        metrics["attention_loss"] = attention_total / example_count
    if optimizer is not None and order_ids is not None:
        metrics.update(order_loss=auxiliary_loss / auxiliary_lines if auxiliary_lines else None,
                       order_lines=auxiliary_lines, order_skipped=example_count - auxiliary_lines)
    if optimizer is None:
        reference = [line.text for line in loader.dataset.lines]
        metrics.update(
            cer=jiwer.cer(reference, predictions),
            wer=jiwer.wer(reference, predictions),
            nonblank_lines=sum(bool(text) for text in predictions),
        )
        if order_ids is not None:
            from .evaluation.analyze_errors import summarize

            analysis = summarize(reference, predictions)
            edits = analysis["character_edits"]
            character_count = analysis["reference_characters"]
            metrics.update(
                same_family_substitutions=edits.get("same_family_replace", 0),
                nonspace_deletions=edits.get("nonspace_delete", 0),
                reference_characters=character_count,
                same_family_per_1000=1000 * edits.get("same_family_replace", 0) / character_count,
            )
    return metrics


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def exclude_infeasible(dataset, feasible_steps=None):
    included, excluded = [], []
    with ZipFile(dataset.archive) as archive:
        for line in dataset.lines:
            with archive.open(dataset.members[line.filename]) as file, Image.open(file) as image:
                steps = time_steps(resized_width(image, dataset.height))
            repeats = sum(first == second for first, second in zip(line.text, line.text[1:]))
            if steps < len(line.text) + repeats:
                excluded.append(line.filename)
            else:
                included.append(line)
                if feasible_steps is not None:
                    feasible_steps[line.filename] = steps
    dataset.lines = included
    return excluded


def plot_history(history, path):
    from matplotlib import pyplot as plt

    epochs = [record["epoch"] for record in history]
    figure, (loss_axes, error_axes) = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
    for split in ("train", "validation"):
        loss_axes.plot(epochs, [record[split]["loss"] for record in history], "o-", label=split.title())
    loss_axes.set(xlabel="Epoch", ylabel="CTC loss")
    loss_axes.legend()
    for metric in ("cer", "wer"):
        scores = [100 * record["validation"][metric] for record in history]
        error_axes.plot(epochs, scores, "o-", label=metric.upper())
    error_axes.set(xlabel="Epoch", ylabel="Validation error (%)")
    error_axes.legend()
    for axes in (loss_axes, error_axes):
        axes.set_xticks(epochs)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--name", default="m3-baseline")
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--validation-limit", type=int)
    parser.add_argument("--resume", action="store_true")
    auxiliary = parser.add_mutually_exclusive_group()
    auxiliary.add_argument("--order-weight", type=float, default=0.0)
    auxiliary.add_argument("--attention-weight", type=float, default=0.0)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0 or args.lr <= 0:
        parser.error("epochs, batch size, and learning rate must be positive, with nonnegative workers")
    if not args.name or Path(args.name).name != args.name or args.name in {".", ".."}:
        parser.error("name must be a single valid filename component")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if not math.isfinite(args.order_weight) or args.order_weight < 0:
        parser.error("order weight must be finite and nonnegative")
    if not math.isfinite(args.attention_weight) or args.attention_weight < 0:
        parser.error("attention weight must be finite and nonnegative")
    torch.manual_seed(args.seed)
    if args.device == "cpu":
        torch.set_num_threads(2)
    train, validation = writer_split(read_labels(args.data / "train_labels.csv"))
    rng = random.Random(args.seed)
    if args.train_limit is not None:
        train = rng.sample(train, args.train_limit)
    if args.validation_limit is not None:
        validation = rng.sample(validation, args.validation_limit)
    if not train or not validation:
        parser.error("training and validation must both contain samples")

    archive = args.data / "train-clean.zip"
    train_data = FidelLines(archive, train, {})
    validation_data = FidelLines(archive, validation, {})
    feasible_steps = {} if args.order_weight else None
    excluded = {
        "train": exclude_infeasible(train_data, feasible_steps),
        "validation": exclude_infeasible(validation_data),
    }
    if not train_data or not validation_data:
        parser.error("both training and validation must contain CTC-feasible lines")
    print("CTC-infeasible exclusions:", {split: len(names) for split, names in excluded.items()}, flush=True)
    vocabulary = build_vocabulary(train_data.lines)
    orders = order_vocabulary(vocabulary) if args.order_weight else {}
    order_ids = None
    order_excluded = []
    if orders:
        for line in train_data.lines:
            projected = [orders[char] for char in line.text]
            repeats = sum(first == second for first, second in zip(projected, projected[1:]))
            if len(projected) + repeats > feasible_steps[line.filename]:
                order_excluded.append(line.filename)
        if len(order_excluded) == len(train_data):
            parser.error("no training lines are feasible for vowel-order CTC")
        print("Auxiliary-only CTC exclusions:", len(order_excluded), flush=True)
        order_ids = torch.tensor([0, 8] + [orders[char] for char in vocabulary])
    train_data.vocabulary = validation_data.vocabulary = vocabulary
    generator = torch.Generator()
    loader_options = {
        "batch_size": args.batch_size, "num_workers": args.workers,
        "collate_fn": collate_lines, "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(train_data, shuffle=True, generator=generator, **loader_options)
    validation_loader = DataLoader(validation_data, shuffle=False, **loader_options)
    order_classes = max(8, *orders.values()) + 1 if orders else 0
    if args.attention_weight:
        from .attention import AttentionCRNN

        model = AttentionCRNN(len(vocabulary) + 2)
    else:
        model = CRNN(len(vocabulary) + 2, order_classes=order_classes)
    model = model.to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    config = {
        "seed": args.seed, "split_seed": 42, "validation_fraction": 0.2,
        "batch_size": args.batch_size, "learning_rate": args.lr,
        "height": 32, "hidden_size": 64, "train_lines": len(train_data),
        "validation_lines": len(validation_data), "characters": len(vocabulary),
        "pilot": args.train_limit is not None or args.validation_limit is not None,
    }
    if args.attention_weight:
        config.update(attention_weight=args.attention_weight, decoder_size=model.decoder.hidden_size)
    order_metadata = {}
    if orders:
        config.update(order_weight=args.order_weight, order_classes=order_classes)
        order_metadata = {"order_vocabulary": orders, "order_only_exclusions": order_excluded}
    checkpoint = Path("checkpoints") / f"{args.name}-last.pt"
    best_path = checkpoint.with_name(f"{args.name}-best.pt")
    output = Path("results") / f"{args.name}.json"
    for path in (checkpoint, output):
        path.parent.mkdir(parents=True, exist_ok=True)
    history = []
    best_cer = float("inf")
    if args.resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (state["config"] != config or state["vocabulary"] != vocabulary
                or state.get("ctc_exclusions", {"train": [], "validation": []}) != excluded
                or any(state.get(key) != value for key, value in order_metadata.items())):
            parser.error("checkpoint configuration differs from this run")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        best_cer = state["best_cer"]
    elif checkpoint.exists() or best_path.exists() or output.exists():
        parser.error("run already exists. Use --resume or a new --name")

    for epoch in range(len(history) + 1, args.epochs + 1):
        started = time.monotonic()
        generator.manual_seed(args.seed + epoch)
        training = run_epoch(model, train_loader, args.device, optimizer, order_ids, args.order_weight,
                             args.attention_weight)
        if orders and training["order_skipped"] != len(order_excluded):
            raise RuntimeError("Batch auxiliary exclusions differ from the preflight")
        evaluation = run_epoch(model, validation_loader, args.device, order_ids=order_ids)
        record = {
            "epoch": epoch, "seconds": round(time.monotonic() - started, 2),
            "device": args.device, "train": training, "validation": evaluation,
        }
        history.append(record)
        improved = evaluation["cer"] < best_cer
        best_cer = min(best_cer, evaluation["cer"])
        state = {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": config,
            "vocabulary": vocabulary, "history": history, "best_cer": best_cer,
            "ctc_exclusions": excluded, **order_metadata,
        }
        if improved:
            save_checkpoint(best_path, state)
        save_checkpoint(checkpoint, state)
        output.write_text(json.dumps({
            "config": config, "best_checkpoint": str(best_path), "history": history,
            "ctc_exclusions": excluded, **order_metadata,
        }, indent=2) + "\n")
        print(json.dumps(record), flush=True)
    plot_history(history, output.with_suffix(".png"))


if __name__ == "__main__":
    main()
