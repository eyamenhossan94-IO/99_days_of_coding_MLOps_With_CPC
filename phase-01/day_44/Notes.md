# Day-044: Model Registry with Stage Promotion & Rollback

## Overview

A model registry tracks versioned model artifacts through lifecycle stages
(`None` -> `Staging` -> `Production` -> `Archived`) and guarantees at most one
active `Production` version per model name with clean rollback support.
