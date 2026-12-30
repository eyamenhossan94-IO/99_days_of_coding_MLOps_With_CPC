# Day-050: Chunked Batch Inference Runner

## Overview

Batch scoring pipelines process large record sets in fixed-size chunks while
isolating bad rows so one malformed input does not abort an entire batch job.
