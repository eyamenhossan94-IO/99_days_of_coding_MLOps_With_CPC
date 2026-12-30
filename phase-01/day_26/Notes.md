# Day-026: Variance Threshold and Correlation Feature Selection

## Overview

Removing zero/near-zero variance features and redundant highly correlated
columns reduces model complexity, training cost, and collinearity.

## Utilities Implemented

- `VarianceSelector`: Drops columns whose variance is at or below `threshold`.
- `pearson_correlation`: Computes Pearson `r` safely with zero-variance guard.
- `drop_correlated_features`: Identifies redundant feature indices above `max_corr`.
