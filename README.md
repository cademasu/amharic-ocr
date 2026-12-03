# Stanford CS230 Amharic OCR

Handwritten Amharic line recognition with a CNN–BiLSTM and connectionist temporal classification (CTC). The study compares training-time vowel-order and attention objectives with decoding-time character-trigram fusion.

The frozen baseline with trigram beam search scored **36.48% CER and 72.64% WER** on 6,035 official Fidel handwritten test lines, versus 40.17% CER and 85.52% WER for plain beam. The public release's test writers overlap with development writers. The [matched validation comparison](results/m5-validation-comparison.json) measures performance on writers held out from model fitting and decoder tuning.

## Setup

Run the commands from the repository root using Python 3.11. A local CPU environment is sufficient for tests and final decoding with a saved checkpoint.

```sh
conda create -n amharic-ocr python=3.11 pip
conda activate amharic-ocr
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Use a CUDA-enabled PyTorch environment for full training. The Colab and Kaggle notebooks keep the runtime's existing compatible PyTorch and torchvision rather than replacing them with the local pins. They install the additional decoding dependency.

| Path | Contents |
| --- | --- |
| `src/` | Data, models, training, decoding, evaluation and figure commands |
| `tests/` | CTC, masking, attention and decoding checks |
| `notebooks/` | One supported cloud notebook per trained model, plus source ZIPs for Colab |
| `results/` | Aggregate experiment metrics, with vector figures and LaTeX tables in `results/final/` |

Keep downloaded datasets, raw predictions, credentials, and checkpoints local. The public code and aggregate metrics do not require a cloud account to inspect.

## Verify the M1 data pipeline

Activate the `amharic-ocr` Conda environment. From the [Fidel release at revision 4734c75](https://huggingface.co/datasets/upanzi/fidel-dataset/tree/4734c75), place `train_labels.csv`, `test_labels.csv`, `train-clean.zip`, and `test-clean.zip` in the ignored `data/` directory. The image archives total approximately 13.5 GB and can be read directly.

```sh
conda activate amharic-ocr
python -m src.check_data --data data --seed 42 --validation-fraction 0.2 --height 32
```

The audit checks ZIP coverage, prints split and tensor statistics, and writes `data/m1-samples.html` with six training and validation image/transcription pairs. Keep the gallery local because it contains dataset images and text. See the [Fidel dataset card](https://huggingface.co/datasets/upanzi/fidel-dataset) for citation and licensing.

Writer splitting excludes official training rows with blank or unknown writer IDs. The validation fraction applies to writers. Transcriptions use NFC and collapse whitespace, including line breaks. The training vocabulary reserves ID 0 for CTC blank and ID 1 for unseen characters. Batches retain unpadded resized widths in pixels for future conversion to model time steps.

The official test labels are used here to audit writer and filename overlap. Reserve the official test images for final evaluation. Report official test scores with the writer-overlap limitation and use the writer-disjoint validation split to assess performance on unseen writers.

## Verify the M2 CRNN and CTC loss

```sh
python -m unittest discover -s tests -v
python -m src.overfit --device cpu --seed 42 --steps 2000
```

The overfit command samples three short lines from the M1 training split and uses its full vocabulary. It reports loss, greedy CER and WER, nonblank prediction count, and mean blank probability during training. The final check requires three exact matches with CTC prefix beam decoding. The command saves metrics to `results/m2-overfit.json` and model and Adam states to the ignored `checkpoints/m2.pt`. Pass `--resume --steps N` for up to N additional updates with the same seed and learning rate, or `--resume --steps 0` to evaluate the checkpoint.

The CNN reduces each image's width from W pixels to ceil(W/2) time steps. The packed bidirectional LSTM processes only valid time steps. Before evaluating CTC, the code checks that the input has enough time steps for every character and a blank between consecutive identical target characters.

The architecture follows [Shi, Bai, and Yao's CRNN](https://arxiv.org/abs/1507.05717) and uses [Graves et al.'s CTC objective](https://doi.org/10.1145/1143844.1143891). The [MPL-2.0 Fidel baseline](https://github.com/cylab-africa/fidel_dataset_benchmarks) provides dataset-specific context for the CRNN and CTC pairing. This project implements its own model and training code.

## Run the M3 baseline

On a CUDA machine with the project environment and the official training ZIP and CSV in `data/`, run from the repository root.

```sh
MPLBACKEND=Agg python -m src.train --device cuda --name m3-baseline --epochs 10 --batch-size 16 --workers 2
```

The trainer keeps the M1 writer split and logs the filenames excluded from CTC loss because their resized widths have too few alignment steps. It computes greedy CER and WER against the original normalized validation labels. Outputs include per-epoch metrics and learning curves in `results/`, the latest checkpoint, and the best checkpoint selected by validation CER. To continue an existing run, use the same run name, batch size, seed, learning rate and data limits, add `--resume`, and set `--epochs` to the total target.

### Free GPU runtimes

Upload `notebooks/m3_colab.ipynb` to [Colab](https://colab.research.google.com/), select a free GPU in **Runtime → Change runtime type**, then run the cells in order and authorize Drive mounting. The notebook keeps the runtime's CUDA-enabled PyTorch and torchvision, downloads the 11.3 GB training ZIP and labels to runtime disk, and saves results and checkpoints in `MyDrive/amharic-ocr/<source SHA-256>/`. Rerunning with the same trainer source automatically resumes from the last completed epoch. A fresh runtime downloads the two training files again.

When prompted for source, upload `notebooks/amharic-ocr-m3-source.zip`. The ZIP preserves the source used by the original Colab run. A compatible published GitHub revision can also be selected in the notebook.

For the auxiliary experiments, use `m4_vowel_order_colab.ipynb` with its matching ZIP or `m4c_attention_kaggle.ipynb` (self-contained source). The equivalent local CUDA commands are below.

```sh
MPLBACKEND=Agg python -m src.train --device cuda --name m4-vowel-order --epochs 10 --batch-size 16 --workers 2 --order-weight 0.2
MPLBACKEND=Agg python -m src.train --device cuda --name m4c-attention --epochs 10 --batch-size 16 --workers 2 --attention-weight 0.2
python -m src.evaluate_attention --device cuda --workers 2
```

For a local CPU pilot, use a separate run name and sample limits.

```sh
MPLBACKEND=Agg python -m src.train --device cpu --name m3-cpu-pilot --epochs 5 --batch-size 4 --train-limit 96 --validation-limit 32
```

## Reproduce the final evaluation

Place the epoch-10 M3 best checkpoint in `checkpoints/m3-baseline-best.pt` and the pinned Fidel files in `data/`. The final evaluator checks the checkpoint and decoder against the M4B validation lock. It fits the trigram on the original training partition and evaluates all 6,035 official handwritten test lines.

```sh
python -m src.final_evaluation
```

The test results are in `results/m5-test.json`. The official test split shares writers with training and validation. Use the writer-disjoint validation table to discuss performance on unseen writers.

The generated aggregate tables and figures are under `results/final/`. To rebuild them, first generate M4 validation predictions from its epoch-10 checkpoint, then run the figure command with an Ethiopic font available locally.

```sh
python -m src.analyze_errors --checkpoint checkpoints/m4-vowel-order-last.pt --output results/m4-error-analysis.json --predictions data/m4-validation-greedy.jsonl
MPLBACKEND=Agg python -m src.final_figures --ethiopic-font /path/to/ethiopic-font.ttf
```

The qualitative figure and per-line predictions are stored under ignored `data/`. Preserve the Fidel image and transcription attribution when using the figure.

### Exact evaluation and independent replication

The [M4B lock](results/m4b-decoding.json) records the original M3 checkpoint SHA-256. Exact replay requires that original checkpoint, which is not included in the code package. The evaluator rejects checkpoints that do not match the supplied lock. To replicate the protocol with a newly trained checkpoint, use a fresh working copy, train M3 and generate a new validation lock before evaluating once on test. Different hardware or software can produce different checkpoint bytes and scores.

```sh
python -m src.decode_experiment --checkpoint checkpoints/m3-baseline-best.pt
python -m src.final_evaluation --checkpoint checkpoints/m3-baseline-best.pt --lock results/m4b-decoding.json
python -m src.paired_analysis --ethiopic-font /path/to/ethiopic-font.ttf
```

The decoder-tuning command writes its own lock and the predictions used in the paired analysis. Preserve the published aggregates when repeating experiments. The paired analysis also needs the M4 validation predictions from the preceding figure instructions. Test outcomes never select weights or decoder settings.

## Data and attribution

The implementation uses original code for this project. Cite the [Fidel paper](https://doi.org/10.1007/s10032-026-00593-7), [CTC](https://doi.org/10.1145/1143844.1143891), and the [CRNN architecture](https://arxiv.org/abs/1507.05717) when reporting these results. Fidel images are released under CC BY 4.0 and the handwritten transcriptions under CC BY-NC-SA 4.0. Obtain data directly from Upanzi Network and follow the dataset's terms. There are no dataset images or line-level transcriptions in the code submission bundle.
