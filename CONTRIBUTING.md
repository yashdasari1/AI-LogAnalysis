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
python evaluate.py --baseline --min-accuracy 0.80
```

CI runs the same checks.

If you change `generate_dataset.py` or `error_types.txt`, regenerate the data with
`python generate_dataset.py` and commit `data/` with your change. If you change the model or training
code, run `python train.py && python evaluate.py` and update the results table in the README.

## Guidelines

- Keep pure parsing logic in `log_utils.py` (no torch import) and add unit tests in `tests/`.
- Use only synthetic log data (see `generate_dataset.py`). Never commit real logs, secrets or personal data.
- Treat all log content as untrusted input.
- Do not commit trained models or generated files (see `.gitignore`).
- New files carry the header `SPDX-License-Identifier: Apache-2.0`.

## License

By contributing you agree your contributions are licensed under the [Apache License 2.0](LICENSE).
