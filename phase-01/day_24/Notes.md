# Day-024: Categorical Feature Encoding

## Overview

Most statistical and gradient-based ML models expect numeric inputs. Categorical
variables must be encoded without introducing unintended ordering or failing on
unseen categories at inference time.

## Techniques Covered

- **OneHotEncoder**: Binary indicator columns with `handle_unknown="ignore"`.
- **OrdinalEncoder**: Explicit ordered category mapping with unknown fallback.
