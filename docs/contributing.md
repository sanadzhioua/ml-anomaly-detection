# Contributing

```sh
python -m venv .venv
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m ruff check src tests
python -m pytest
python -m mkdocs build --strict
```

Activate the virtual environment between creation and installation. Tests cover label alignment, disjoint user groups, training-only vocabulary fitting, ranking direction and persistence of the fitted bundle. For an experimental change, rerun the demo and report the input, seed, split and metrics.
