"""Hospital assignments over training positions only."""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from .data import LabeledRows
from .randomness import Stream, rng


class Partition(StrEnum):
    IID = "iid"
    DIRICHLET = "dirichlet"
    ONCOLOGY = "oncology"


@dataclass(frozen=True)
class Hospital:
    rows: LabeledRows
    weight: float


@dataclass(frozen=True)
class Allocation:
    hospitals: tuple[Hospital, ...]
    attempts: int


def partition(
    train: LabeledRows, kind: Partition, seed: int, clients: int = 3, *,
    alpha: float = 0.1, min_site_size: int = 10, max_attempts: int = 1000,
) -> Allocation:
    """Generate one allocation. Changing a scheme never consumes another scheme's draws."""
    kind = Partition(kind)
    if type(clients) is not int or clients < 2:
        raise ValueError("hospital partitions require at least two clients")
    if type(min_site_size) is not int or min_site_size < 1:
        raise ValueError("min_site_size must be a positive integer")
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    n = len(train.labels)
    if n < clients * min_site_size:
        raise ValueError(f"{clients} hospitals need at least {clients * min_site_size} training rows")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be positive and finite")
    if not np.isin(train.labels, [-1, 1]).all():
        raise ValueError("training labels must be +1 or -1")

    stream_id = {Partition.IID: 1, Partition.DIRICHLET: 2, Partition.ONCOLOGY: 3}[kind]
    random = rng(seed, Stream.SPLIT, stream_id)
    attempts = 1
    if kind == Partition.IID:
        positions = np.array_split(random.permutation(n), clients)
    else:
        malignant, benign = (random.permutation(np.flatnonzero(train.labels == label))
                             for label in (1, -1))
        if kind == Partition.DIRICHLET:
            for attempts in range(1, max_attempts + 1):
                counts = [random.multinomial(len(group), random.dirichlet([alpha] * clients))
                          for group in (malignant, benign)]
                if np.min(counts[0] + counts[1]) >= min_site_size:
                    break
            else:
                raise ValueError(f"Dirichlet minimum {min_site_size} unmet after {max_attempts} attempts")
            positive, negative = [np.split(group, np.cumsum(sizes)[:-1])
                                  for group, sizes in zip((malignant, benign), counts)]
        else:
            focus = round(0.70 * len(malignant))
            positive = [malignant[:focus], *np.array_split(malignant[focus:], clients - 1)]
            # Balance benign cases, moving them only if needed to meet the size floor.
            sizes = np.array([len(group) for group in np.array_split(benign, clients)])
            minimum = np.maximum(0, min_site_size - np.array(list(map(len, positive))))
            if minimum.sum() > len(benign):
                raise ValueError("oncology concentration cannot meet the minimum site size")
            sizes = np.maximum(sizes, minimum)
            while sizes.sum() > len(benign):
                sizes[np.argmax(sizes - minimum)] -= 1
            negative = np.split(benign, np.cumsum(sizes)[:-1])
        positions = [random.permutation(np.concatenate(pair)) for pair in zip(positive, negative)]

    return Allocation(tuple(Hospital(train.take(pos), len(pos) / n) for pos in positions), attempts)
