# Day-046: Population Stability Index (PSI) Data Drift Detector

## Overview

Population Stability Index (PSI) compares a live serving feature distribution
against the training baseline across quantile bins:
- `PSI < 0.10`: No significant drift
- `0.10 <= PSI < 0.25`: Moderate drift (monitor)
- `PSI >= 0.25`: Significant drift (alert / retrain)
