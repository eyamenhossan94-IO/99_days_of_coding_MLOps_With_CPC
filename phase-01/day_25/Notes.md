# Day-025: Outlier Detection (IQR and Z-Score)

## Overview

Extreme values can distort means, standard deviations, and linear models.
Detecting and capping outliers systematically prevents single-sample spikes
from corrupting downstream training.

## Methods Implemented

- **IQR Fence (`iqr_bounds`)**: Uses `Q1 - k * IQR` and `Q3 + k * IQR`.
- **Z-Score Mask (`zscore_outliers`)**: Flags points exceeding a standard
  deviation threshold while guarding zero-variance series.
- **Winsorization (`clip_to_bounds`)**: Clamps values cleanly to lower/upper
  fences.
