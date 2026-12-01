# Contributing

Thanks for helping. Issues and pull requests are welcome.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

On Linux/macOS activate with `source .venv/bin/activate`.

## Before you open a pull request

```powershell
ruff check .
ruff format .
bandit -q -r *.py
pytest
```

CI runs the same checks.

## Guidelines

- Keep pure parsing logic in `log_utils.py` (no torch import) and add unit tests in `tests/`.
- Use only synthetic log data. Never commit real logs, secrets or personal data.
- Treat all log content as untrusted input.
- Do not commit trained models or generated files (see `.gitignore`).
- New files carry the header `SPDX-License-Identifier: Apache-2.0`.

## License

By contributing you agree your contributions are licensed under the [Apache License 2.0](LICENSE).
