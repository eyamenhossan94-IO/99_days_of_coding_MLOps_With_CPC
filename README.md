# 99_days_of_coding_MLOps_With_CPC

This repository tracks a 99-day MLOps and machine-learning coding journey.

## Repository layout

- `phase-01/` contains the current set of numbered notebooks, Python modules,
  and supporting notes (`day-001` through `day_52`).
- `phase-01/day_22/` – `phase-01/day_26/`: Preprocessing, encoding, outlier detection, and feature selection.
- `phase-01/day_27/` – `phase-01/day_38/`: Cross-validation, classical ML models, hyperparameter search, ROC-AUC, and bootstrap evaluation.
- `phase-01/day_39/` – `phase-01/day_43/`: Text vectorization, time-series features, schema validation, dataset versioning, and experiment tracking.
- `phase-01/day_44/` – `phase-01/day_52/`: Model registry, feature store, PSI drift detection, latency monitoring, canary/shadow routing, caching, batch inference, retraining policy, and end-to-end MLOps pipeline orchestration.
- `day_007.ipynb` is kept at the repository root as an additional practice
  notebook.

## Running Python module tests

Run all module unit tests (`day_22` through `day_52`):

```powershell
22..52 | ForEach-Object { python -m unittest discover -s "phase-01/day_$_" }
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