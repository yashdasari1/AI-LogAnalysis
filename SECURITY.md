# Security Policy

## Reporting a vulnerability

Please do **not** open a public issue for security problems. Use GitHub's
private reporting instead: on the repository page choose **Security** →
**Report a vulnerability**. Expect an initial reply within a few days.

## Security design notes

- Log files are treated as untrusted input. Lines are length-capped, undecodable bytes are replaced,
  and control characters are stripped before anything is printed to the terminal.
- Model weights are saved and loaded as `safetensors` (`use_safetensors=True`), never as pickle.
- The base model is downloaded from Hugging Face at a pinned commit.
- Retraining on a log file is **opt-in** (`--retrain`). Retraining on logs you do not control lets an
  attacker poison the model, so review the data first.
- Model saves are atomic: a failed save cannot destroy the existing model.
- Never commit real production logs. They often contain credentials, tokens, IPs and personal data.
- Only load model directories you trained yourself or fully trust.
