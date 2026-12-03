"""Score the hybrid readouts on the frozen M4B evaluation cohort."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from ..attention import AttentionCRNN
from ..ctc import greedy_decode
from ..data import FidelLines, collate_lines, read_labels, writer_split
from .decode_experiment import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/m4c-attention-last.pt"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--baseline", type=Path, default=Path("results/m3-baseline.json"))
    parser.add_argument("--m4b", type=Path, default=Path("results/m4b-decoding.json"))
    parser.add_argument("--output", type=Path, default=Path("results/m4c-comparison.json"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    started = time.monotonic()
    torch.set_num_threads(4)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    baseline = json.loads(args.baseline.read_text())
    m4b = json.loads(args.m4b.read_text())
    if any(config.get(key) != value for key, value in baseline["config"].items()):
        parser.error("hybrid training configuration differs from M3")
    history = state["history"]
    if len(history) != len(baseline["history"]) or history[-1]["epoch"] != m4b["checkpoint_epoch"]:
        parser.error("hybrid checkpoint must match the M3/M4B epoch budget")
    if state["ctc_exclusions"] != baseline["ctc_exclusions"]:
        parser.error("hybrid CTC exclusions differ from M3")
    batches = (config["train_lines"] + config["batch_size"] - 1) // config["batch_size"]
    steps = batches * len(history)
    if any(int(entry["step"]) != steps for entry in state["optimizer"]["state"].values()):
        parser.error("optimizer updates differ from the matched epoch budget")
    train, val = writer_split(read_labels(args.data / "train_labels.csv"),
                              config["validation_fraction"], config["split_seed"])
    train_excluded = set(state["ctc_exclusions"]["train"])
    validation_excluded = set(state["ctc_exclusions"]["validation"])
    calibration = set(m4b["calibration_writers"])
    lines = [line for line in val if line.filename not in validation_excluded and line.writer not in calibration]
    references = [line.text for line in lines]
    if (len(lines) != m4b["evaluation_lines"] or len({line.writer for line in lines}) != m4b["evaluation_writers"]
            or sum(map(len, references)) != m4b["reference_characters"]
            or sum(len(text.split()) for text in references) != m4b["reference_words"]):
        parser.error("evaluation cohort differs from M4B")

    vocabulary = state["vocabulary"]
    model = AttentionCRNN(len(vocabulary) + 2, config["hidden_size"], config["decoder_size"])
    model.load_state_dict(state["model"])
    model.to(args.device).eval()
    dataset = FidelLines(args.data / "train-clean.zip", lines, vocabulary, config["height"])
    loader = DataLoader(dataset, batch_size=config["batch_size"], collate_fn=collate_lines,
                        num_workers=args.workers, timeout=60 if args.workers else 0)
    ctc_predictions, attention_predictions = [], []
    with torch.inference_mode():
        for images, _, widths, _ in loader:
            encoded, lengths = model.encode(images.to(args.device), widths)
            probabilities = model.classifier(encoded).log_softmax(dim=-1)
            ctc_predictions.extend(greedy_decode(probabilities, lengths, vocabulary))
            attention_predictions.extend(model.attention_greedy(model.memory(encoded, lengths), lengths, vocabulary))
    familiar = {word for line in train if line.filename not in train_excluded for word in line.text.split()}
    metrics = {
        "m3_greedy": m4b["metrics"]["greedy"],
        "m4b_lm_beam": m4b["metrics"]["lm_beam"],
        "m4c_ctc_greedy": evaluate(references, ctc_predictions, familiar),
        "m4c_attention_greedy": evaluate(references, attention_predictions, familiar),
    }
    result = {
        "checkpoint_sha256": sha256(args.checkpoint.read_bytes()).hexdigest(),
        "epoch": history[-1]["epoch"], "sample_count": len(lines),
        "optimizer_steps": steps, "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "training_seconds": round(sum(epoch["seconds"] for epoch in history), 2),
        "evaluation_device": args.device, "evaluation_seconds": round(time.monotonic() - started, 2),
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for label, values in metrics.items():
        print(f"{label:24} CER {values['cer']:.2%}  WER {values['wer']:.2%}")


if __name__ == "__main__":
    main()
