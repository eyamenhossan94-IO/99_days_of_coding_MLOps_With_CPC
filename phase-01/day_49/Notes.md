# Day-049: Prediction Cache with LRU Eviction & TTL

## Overview

Caching repeated inference requests reduces compute cost and latency.
Combining LRU eviction (`OrderedDict`) with per-entry TTL keeps memory bounded
and prevents stale predictions after model updates.
