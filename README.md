# 99_days_of_coding_MLOps_With_CPC

This repository tracks a 99-day MLOps and machine-learning coding journey.

## Repository layout

- `phase-01/` contains the current set of numbered notebooks, Python modules,
  and supporting notes (`day-001` through `day_23`).
- `phase-01/day_22/` covers leakage-free splitting, mean imputation, and
  standard scaling with unit tests.
- `phase-01/day_23/` covers regression and binary classification evaluation
  metrics with unit tests.
- `day_007.ipynb` is kept at the repository root as an additional practice
  notebook.

## Running Python module tests

```bash
python -m unittest discover -s phase-01/day_22 -v
python -m unittest discover -s phase-01/day_23 -v
```

## Working with notebooks

Use Jupyter Notebook or JupyterLab to open and run the notebooks:

```bash
python -m pip install jupyter
jupyter lab
```

Run notebooks from the top down and check that any required datasets or
packages are available before executing a later cell. Notebook outputs should
be reviewed before committing changes.