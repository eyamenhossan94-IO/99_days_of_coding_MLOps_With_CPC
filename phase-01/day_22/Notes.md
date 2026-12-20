# Day-022: Leakage-Free Train/Test Split, Imputation, and Feature Scaling

## Overview

Before training any machine learning model, raw features must be split, imputed,
and scaled consistently. A common mistake in beginner notebooks is fitting an
imputer or scaler on the entire dataset before splitting, which leaks test
statistics into training.

## Key Principles

1. **Split first, transform second**: Fit imputation statistics (mean/median)
   and scaling parameters (min/max or mean/std) strictly on the training split.
2. **Reuse fitted parameters on test/inference data**: Transform validation and
   test sets using the exact training statistics.
3. **Zero-variance safety**: Guard against division by zero when a feature has
   identical values across all training samples.

## Included Files

- `preprocessing_pipeline.py`: Pure-Python `train_test_split`, `MeanImputer`,
  `MinMaxScaler`, and `StandardScaler` implementations.
- `test_preprocessing.py`: Unit tests verifying leakage-free fitting and edge
  cases.
