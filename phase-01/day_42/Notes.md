# Day-042: Deterministic Dataset Versioning & Checksums

## Overview

Reproducible ML requires knowing the exact dataset snapshot used to train a
model. Canonical JSON hashing produces stable SHA-256 dataset fingerprints
regardless of dictionary key order.
