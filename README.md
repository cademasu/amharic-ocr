# Amharic Handwriting Recognition

A Stanford CS230 project that recognizes handwritten Amharic lines from the [Fidel dataset](https://doi.org/10.1007/s10032-026-00593-7). It compares a CNN–BiLSTM with CTC against three ways to incorporate linguistic information.

| Experiment | Approach |
| --- | --- |
| M3 | CNN–BiLSTM with character CTC |
| M4 | Shared encoder with a vowel-order CTC objective |
| M4B | Character-trigram language model fused with CTC prefix beam search |
| M4C | Joint CTC and autoregressive attention, evaluated with both readouts |

M4B was the strongest tested approach. It reached 36.48% character error and 72.64% word error on the official release's handwritten test set. That split overlaps in writers with development data. The separate 66-writer validation comparison holds writers out from both training and decoder tuning.

## Setup

Use Python 3.11 from the repository root. CPU is enough for tests and the locked test decoder. Full training requires a CUDA GPU.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Obtain the [pinned Fidel release](https://huggingface.co/datasets/upanzi/fidel-dataset/tree/4734c75d8c73ddfb2e2227361c8cf6ea930cdda3) and place `train_labels.csv` and `train-clean.zip` in `data/`. Add `test_labels.csv` and `test-clean.zip` for final evaluation. The code reads both archives directly. Images are CC BY 4.0 and handwritten transcriptions are CC BY-NC-SA 4.0.

## Reproduce the experiments

Use the [Kaggle notebook](notebooks/reproduce_experiments.ipynb) with Internet and a GPU for training. Choose a run, record its Git revision, and save the outputs. Attach prior outputs to run dependent stages. The notebook retains Kaggle's compatible CUDA builds of PyTorch and torchvision.

For local CUDA runs, train with the same settings in [the experiment configuration](configs/experiments.json). The default optimizer learning rate is 0.001 and the seed is 42.

```sh
python -m src.train --device cuda --name m3-baseline --epochs 10 --batch-size 16 --workers 2
python -m src.train --device cuda --name m4-vowel-order --epochs 10 --batch-size 16 --workers 2 --order-weight 0.2
python -m src.train --device cuda --name m4c-attention --epochs 10 --batch-size 16 --workers 2 --attention-weight 0.2
```

Tune the language model on held-out validation writers, compare the hybrid readouts, then evaluate the locked M3 decoder once on test.

```sh
python -m src.evaluation.decode_experiment
python -m src.evaluation.evaluate_attention --device cuda
python -m src.evaluation.final_evaluation
```

The validation run writes the decoder settings and checkpoint SHA-256 to `results/m4b-decoding.json`. The test evaluator requires a matching checkpoint and lock. A fresh training run reproduces the protocol, with potential numerical differences across devices and software versions. Exact replay requires the original checkpoint and lock. Checkpoints, metrics, predictions, and figures stay in ignored local directories.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/` | Data loading, model architectures, training, and data sanity checks |
| `src/evaluation/` | Decoder tuning, validation and test evaluation, error analysis, and paired statistics |
| `configs/` | Shared training settings used by the notebook |
| `notebooks/` | Hosted training and evaluation workflow |
| `tests/` | Model, attention, alignment, and decoding checks |

For diagnostics, `python -m src.check_data` audits the dataset and `python -m src.overfit` runs the small CTC memorization check. The evaluation modules expose their inputs through `--help`. The optional figure and paired-analysis modules require an Ethiopic font and local predictions. Generate the M4 validation predictions with `python -m src.evaluation.analyze_errors --checkpoint checkpoints/m4-vowel-order-last.pt --predictions data/m4-validation-greedy.jsonl`.

The recognizer builds on [CTC](https://doi.org/10.1145/1143844.1143891) and the [CRNN architecture](https://arxiv.org/abs/1507.05717).
