"""Stable stream numbers. Append new IDs without renumbering old ones."""

from enum import IntEnum

import numpy as np

from .config import validate_seed


class Stream(IntEnum):
    SPLIT = 1
    BATCHES = 2
    INITIALIZATION = 3
    VALIDATION = 4
    TRAIN_FORWARD = 5
    PILOTS = 6
    PRODUCTION = 7
    ACCURACY_SUBSET = 8
    ACCURACY_FORWARD = 9
    FINAL_EVALUATION = 10


def rng(seed: int, stream: Stream, *indices: int) -> np.random.Generator:
    """Recreate one independent stream by its ordered integer address."""
    validate_seed(seed)
    if not isinstance(stream, Stream):
        raise ValueError("use a named Stream")
    if any(type(i) is not int or not 0 <= i < 2**32 for i in indices):
        raise ValueError("indices must be unsigned 32-bit integers")
    sequence = np.random.SeedSequence(seed, spawn_key=(int(stream), *indices))
    return np.random.Generator(np.random.PCG64(sequence))
