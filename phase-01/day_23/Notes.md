# Day-023: Model Evaluation Metrics for Regression and Classification

## Overview

Choosing the right evaluation metric is critical in MLOps pipelines because
accuracy alone can mislead on imbalanced datasets, and different regression
metrics penalize outliers differently.

## Regression Metrics

- **MAE (Mean Absolute Error)**: Average absolute error in target units.
- **RMSE (Root Mean Squared Error)**: Penalizes larger errors more heavily.
- **$R^2$ Score**: Proportion of target variance explained by predictions.

## Classification Metrics

- **Confusion Matrix**: `TP`, `FP`, `TN`, `FN` counts for binary decisions.
- **Precision**: Share of positive predictions that were actually positive.
- **Recall**: Share of actual positives that were detected.
- **F1 Score**: Harmonic mean of precision and recall.

## Run Tests

```bash
python -m unittest discover -s phase-01/day_23 -v
```
