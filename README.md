# AI-Powered Error Log Classification & Self-Learning

**LogSenseAI** is an AI/ML-powered tool built on a fine-tuned BERT model designed to intelligently analyze and classify various types of error logs. It doesn’t just stop at classification — it continually learns and adapts over time, becoming smarter with each new log.

---

## 🚀 Key Features

- 🧠 **Deep Log Understanding**: Utilizes a BERT-based model for advanced natural language understanding of logs.
- 🗂️ **Error Classification**: Automatically categorizes logs into meaningful error types.
- 🔁 **Opt-in Retraining**: Fine-tune the model on newly analyzed logs to adapt to your system.
- ⚙️ **Scriptable CLI**: Plain command-line tools with exit codes, easy to wire into CI/CD.

---

## 📦 Use Cases

- Monitoring system and application logs to detect emerging error patterns.
- Analyzing crash logs to expedite root cause analysis.
- Supporting automated categorization within observability and incident response tools.
- Enhancing proactive error detection to improve system reliability.

---

## 🛠️ How It Works

1. Ingests raw error logs from various sources.
2. Applies a fine-tuned BERT-based NLP model to interpret and understand log content.
3. Classifies each log entry into one of the error categories listed in `error_types.txt`.
4. Optionally fine-tunes the model on new logs (`--retrain`).

---

## 🔄 Continual Learning

You can keep the model current by:

- Fine-tuning on new, domain-specific logs you choose (`--retrain`).
- Reviewing those logs first: retraining on untrusted logs can poison the model.

---

## 📥 Installation

Requires Python 3.10+.

```bash
git clone https://github.com/yashdasari1/AI-LogAnalysis.git
cd AI-LogAnalysis
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 🧑‍💻 Usage

1. Train the model once on the sample logs (downloads `bert-base-uncased`, saves to `./trained_model`):

   ```bash
   python Error_Classifier_Initial_Training.py
   ```

2. Classify a log file:

   ```bash
   python Analyze_Logs_Errors.py logs/test3.txt
   ```

3. Optionally fine-tune the model on that log file (opt-in, see [SECURITY.md](SECURITY.md)):

   ```bash
   python Analyze_Logs_Errors.py logs/test3.txt --retrain
   ```

Run either script with `--help` for all options (`--model-dir`, `--epochs`, `--batch-size`, ...).

### Log format and labels

Lines must look like `2025-01-25 16:05:00 ERROR [Component] - ExceptionName: message`.
The label is `ERROR_ExceptionName` or `WARNING_ExceptionName` and must be listed in
[`error_types.txt`](error_types.txt). Lines with unlisted types are skipped with a warning.
To learn a new type, add it to `error_types.txt` and train again from scratch: retraining
cannot add new outputs to an existing model.

---

## 🧪 Development

```bash
pip install -r requirements-dev.txt
ruff check . && pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

---

## 📄 License

This project is licensed under the [Apache License 2.0](LICENSE).

---

## 🤝 Contributing

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md). Report vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

---

## 📞 Contact

For questions or support, please open an issue on GitHub or contact yashwanthdasari10@gmail.com.

---

*Thanks for using LogSenseAI — bringing intelligence and adaptability to your log analysis!*
