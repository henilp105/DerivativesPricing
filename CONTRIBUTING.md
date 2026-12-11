# Contributing

This project welcomes contributions. Please keep changes:

- Mathematically correct and numerically stable
- Typed and validated at public boundaries
- Covered by tests for new pricing, calibration, or data-cleaning behavior
- Documented with module and public-function docstrings

## Development setup

`zsh` treats unquoted square brackets as globs, so quote the extra:

```bash
pip install -e ".[dev,econometrics]"
```

`dev` installs pytest, matplotlib, ruff, and mypy. `econometrics` installs `arch` for GJR-GARCH fitting. Core pricing, implied volatility, SVI/SABR, and chain cleaning do not import `arch` until a GARCH function is called.

## Checks

```bash
ruff check src tests scripts
mypy src
pytest -v
```

Offline research pipeline (no market-data network calls):

```bash
python scripts/run_quant_research_pipeline.py --ticker SPY --offline
```

## Code style

- Type hints on public functions
- Docstrings on modules and public functions
- Ruff and mypy configuration live in `pyproject.toml`
- Do not commit `.vscode/`, `.egg-info/`, or generated `reports/`
