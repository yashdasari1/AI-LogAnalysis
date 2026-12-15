# AI-LogAnalysis

[![CI](https://github.com/yashdasari1/AI-LogAnalysis/actions/workflows/ci.yml/badge.svg)](https://github.com/yashdasari1/AI-LogAnalysis/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

AI-LogAnalysis reads application logs and sorts every `ERROR` and `WARNING` line into one of
74 error types (timeouts, deadlocks, expired certificates, low disk space, ...) with a fine-tuned
BERT model. It ships with a reproducible synthetic dataset, an evaluation script with a baseline to
beat, and plain CLI tools you can wire into CI or an incident workflow.

**The model never sees the answer.** Labels come from the exception name in each line
(`... - SQLTimeoutException: ...` is `ERROR_SQLTimeoutException`), so the classifier is given the line
*without* its timestamp and exception name and has to infer the type from the severity, component and
message. That is what makes it useful on logs where the exception name is missing, generic
(`Exception`, `RuntimeError`) or unfamiliar.

---

## Results

Scored on `data/test.txt`: 888 lines, 12 per error type, written with **phrasings that never appear
in the training data**, so the numbers measure generalisation rather than memorisation.

| Model | Accuracy | Macro F1 | Needs |
|---|---|---|---|
| TF-IDF + logistic regression (baseline) | 83.6% | 0.827 | scikit-learn, seconds on a CPU |
| Fine-tuned `bert-base-uncased` (8 epochs, lr 5e-5) | 61.4% | 0.545 | torch, one-time 440 MB download, about 25 min on a 16-core CPU |

**On this benchmark the simple baseline beats BERT.** The training set has only two phrasings per error
type, so BERT memorises them (validation loss 0.004) and then stumbles on the held-out phrasing in the
test set. TF-IDF gets more from shared keywords. With the old 3 epochs at lr 2e-5, BERT was undertrained
and scored 56.3%. More varied training data, such as several phrasings per type or real reviewed logs,
is what would let BERT pull ahead; treat the BERT row as a starting point, not a ceiling.

Reproduce:

```bash
python evaluate.py --baseline        # baseline: trains and scores in a few seconds
python train.py && python evaluate.py
```

Sample output of `python evaluate.py --baseline`:

```text
Model:     TF-IDF + logistic regression (baseline)
Test set:  888 lines, 74 classes
Accuracy:  83.6%
Macro F1:  0.827
Time:      7.2s

Hardest classes (F1):
  0.00  ERROR_CacheEvictionException
  0.00  ERROR_InvalidRequestException
  0.11  ERROR_InvalidConfigurationException
  0.32  ERROR_CacheInitializationException
  0.36  WARNING_HighMemoryUsageWarning

Most common mistakes (true -> predicted, count):
  ERROR_InvalidRequestException -> ERROR_UnauthorizedAccessException  x12
  ERROR_CacheEvictionException -> ERROR_CacheInitializationException  x9
  ERROR_CacheInitializationException -> ERROR_CacheEvictionException  x8
  ERROR_FileCorruptionException -> ERROR_FileNotFoundException  x8
  ERROR_InvalidConfigurationException -> ERROR_MissingConfigurationException  x8
```

The mistakes are the honest kind: classes that mean nearly the same thing (cache initialisation vs.
cache eviction, missing vs. invalid configuration) and held-out phrasings that share no words with
the training examples.

---

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/yashdasari1/AI-LogAnalysis.git
cd AI-LogAnalysis
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

1. Train once (downloads `bert-base-uncased` at a pinned commit, saves to `./trained_model`):

   ```bash
   python train.py
   ```

2. Classify a log file:

   ```bash
   python analyze.py logs/sample3.txt
   ```

   Each line is printed with its predicted type, the model's confidence and the parsed timestamp,
   severity, component and exception, followed by a count of lines per error type.

3. Optionally fine-tune the model on that file (opt-in, see [SECURITY.md](SECURITY.md)):

   ```bash
   python analyze.py logs/sample3.txt --retrain
   ```

Every script has `--help`. `train.py` also takes `--model-dir`, `--epochs`, `--batch-size`, `--lr` and `--seed`;
`--mode retrain` needs an explicit `--log-file`.

---

## How it works

1. `log_utils.read_log_lines` streams `ERROR`/`WARNING` lines from a file, safely (length-capped,
   undecodable bytes replaced).
2. `log_utils.model_input` drops the timestamp and the exception name.
3. A BERT sequence classifier with one output per entry in `error_types.txt` predicts the type.
4. `train.py` fine-tunes `bert-base-uncased` on `data/train.txt`; `evaluate.py` scores the result on
   `data/test.txt`.

### Dataset

`generate_dataset.py` writes `data/train.txt` (2,946 lines) and `data/test.txt` (888 lines). Every
error type has three hand-written message templates and a few typical components; two templates feed
the training set and the third is held out for the test set. Values such as paths, hosts, users and
durations are randomised with a fixed seed, so the files are reproducible and contain no real logs or
personal data. A test checks that the committed files match the generator.

```bash
python generate_dataset.py --seed 42 --train-per-label 40 --test-per-label 12
```

### Log format and labels

Lines look like `2025-01-25 16:05:00 ERROR [Component] - ExceptionName: message`. The label is
`ERROR_ExceptionName` or `WARNING_ExceptionName` and must be listed in
[`error_types.txt`](error_types.txt); lines with unlisted types are skipped with a warning. To add a
type, add it to `error_types.txt` and three templates to `generate_dataset.py`, regenerate the data and
train from scratch: retraining cannot add outputs to an existing model.

### Project layout

| Path | What it is |
|---|---|
| `analyze.py` | CLI: classify a log file, optionally retrain on it |
| `train.py` | CLI: initial training or retraining |
| `evaluate.py` | CLI: accuracy, macro F1, hardest classes, common mistakes |
| `generate_dataset.py` | builds the synthetic train/test data |
| `log_classifier.py` | torch code: dataset, batching, training loop, safe model save/load |
| `log_utils.py` | dependency-free parsing and metrics (unit-tested without torch) |
| `data/` | generated train and test sets |
| `logs/` | small example log files to try `analyze.py` on |

---

## Limitations

- The data is synthetic. Real logs are messier, so expect lower scores on your own systems until you
  fine-tune on reviewed examples of them.
- The validation loss printed during training comes from a split of the *training* phrasings and is
  optimistic; trust `evaluate.py`.
- Some types overlap by design (e.g. `CacheEvictionException` vs. `CacheEvictionWarning`, which differ
  only in severity), mirroring how real teams label errors.

---

## Development

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check . && bandit -q -r *.py && pytest
```

CI runs these checks plus the baseline evaluation, which fails the build if accuracy drops below 80%.
See [CONTRIBUTING.md](CONTRIBUTING.md).

---

## License

[Apache License 2.0](LICENSE). Report vulnerabilities privately as described in
[SECURITY.md](SECURITY.md).

## Contact

Open an issue on GitHub or email yashwanthdasari10@gmail.com.
