# Day-048: Canary & Shadow Deployment Traffic Router

## Overview

Rolling out a new model directly to 100% of traffic is risky. Canary routing
sends a small deterministic percentage of requests to the candidate model, while
shadow mode logs candidate predictions without affecting live responses.
