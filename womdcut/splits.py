"""Development and confirmation subsets.

Every threshold, covariate set and model specification is chosen on the development subset only: 15% of the
shards of each split, drawn once with a fixed seed. The remaining 85% (the confirmation subset) are analysed
once, after the analysis plan is frozen (prereg/ANALYSIS_PLAN.md). Shards hold scenarios in shuffled order,
and a 20 s segment lies in exactly one shard of `training_20s`, so the two subsets share no segment there.
"""
from __future__ import annotations

from functools import cache

import numpy as np

from womdcut import paths

DEV_SHARE = 0.15
SEED = 20261208


@cache
def dev_shards(split: str) -> frozenset[int]:
    """Shard indices of the development subset of `split` (also defined for the shards we did not download)."""
    n = paths.SPLITS[split][1]
    rng = np.random.default_rng([SEED, sum(map(ord, split))])
    return frozenset(int(i) for i in rng.permutation(n)[:round(DEV_SHARE * n)])


def is_dev(split: str, shard: int) -> bool:
    return split in paths.SPLITS and int(shard) in dev_shards(split)
