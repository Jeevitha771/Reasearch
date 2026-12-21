"""Finite Pauli counts and an append-only ledger. No allocation policy."""

from dataclasses import asdict, dataclass
from enum import StrEnum
import json
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike


PROBABILITY_TOLERANCE = 1e-12


class Stage(StrEnum):
    TRAIN_FORWARD = "train_forward"
    VALIDATION_FORWARD = "validation_forward"
    VALIDATION_SHIFT = "validation_shift"
    PILOT = "pilot"
    PRODUCTION = "production"
    DIAGNOSTIC = "diagnostic"
    ACCURACY_FORWARD = "accuracy_forward"
    FINAL_EVALUATION = "final_evaluation"


@dataclass(frozen=True)
class ShotContext:
    stage: Stage = Stage.DIAGNOSTIC
    method: str = "diagnostic"
    round: int = 0
    client: int | str = "unspecified"
    example: int = 0
    angle: int | None = None
    sign: int | None = None

    def __post_init__(self):
        if not isinstance(self.stage, Stage) or not self.method:
            raise ValueError("context requires a named stage and method")
        for value in (self.round, self.example):
            if type(value) is not int or value < 0:
                raise ValueError("round and example must be nonnegative integers")
        if self.angle is not None and (type(self.angle) is not int or self.angle < 0):
            raise ValueError("angle must be a nonnegative integer")
        if self.sign is not None and (type(self.sign) is not int or self.sign not in (-1, 1)):
            raise ValueError("sign must be +1 or -1")


def probabilities(value: ArrayLike) -> np.ndarray:
    if np.asarray(value).dtype.kind not in "iuf":
        raise ValueError("probabilities must be real numbers")
    result = np.asarray(value, dtype=float)
    if not np.isfinite(result).all() or np.any(result < -PROBABILITY_TOLERANCE) or np.any(
        result > 1 + PROBABILITY_TOLERANCE
    ):
        raise ValueError("probabilities must be finite and in [0, 1] within 1e-12")
    return np.clip(result, 0, 1)


def shot_counts(value: ArrayLike, shape: tuple[int, ...]) -> np.ndarray:
    counts = np.asarray(value)
    if counts.dtype.kind not in "iu" or np.any(counts < 1) or np.any(counts > np.iinfo(np.int64).max):
        raise ValueError("shots must be positive signed-64-bit integers")
    try:
        return np.broadcast_to(counts, shape).astype(np.int64)
    except ValueError as exc:
        raise ValueError("shots must broadcast to the settings shape") from exc


@dataclass(frozen=True)
class ShotEstimate:
    plus_counts: int | np.ndarray
    shots: int | np.ndarray

    def __post_init__(self):
        plus = np.asarray(self.plus_counts)
        counts = shot_counts(self.shots, plus.shape)
        if plus.dtype.kind not in "iu" or np.any(plus < 0) or np.any(plus > counts):
            raise ValueError("positive counts must be integers between zero and shots")
        if plus.ndim:
            plus, counts = plus.copy(), counts.copy()
            plus.flags.writeable = counts.flags.writeable = False
            object.__setattr__(self, "plus_counts", plus)
            object.__setattr__(self, "shots", counts)
        else:
            object.__setattr__(self, "plus_counts", int(plus))
            object.__setattr__(self, "shots", int(counts))

    @property
    def mean(self) -> float | np.ndarray:
        return 2 * self.plus_counts / self.shots - 1


@dataclass(frozen=True)
class ShotRecord:
    request: int
    context: ShotContext
    shots_per_repeat: int
    repetitions: int
    actual_shots: int
    plus_counts: int


@dataclass(frozen=True)
class DiscardRecord:
    request: int
    reason: str


class ShotLedger:
    def __init__(self):
        self._entries = []
        self._next_request = 0

    @property
    def entries(self) -> tuple[ShotRecord | DiscardRecord, ...]:
        return tuple(self._entries)

    @property
    def total_shots(self) -> int:
        return sum(e.actual_shots for e in self._entries if isinstance(e, ShotRecord))

    def record(self, result: ShotEstimate, contexts: tuple[ShotContext, ...],
               *, repetitions: int = 1) -> int:
        """A vectorized request logs one row per circuit, summing repeated draws."""
        if type(repetitions) is not int or repetitions < 1:
            raise ValueError("repetitions must be a positive integer")
        plus, counts = np.asarray(result.plus_counts), np.asarray(result.shots)
        if repetitions > 1:
            if plus.shape[0] != repetitions:
                raise ValueError("repetitions must match the first outcome axis")
            plus_sum, n = plus.sum(axis=0, dtype=object).ravel(), counts[0].ravel()
            if not np.all(counts == counts[0]):
                raise ValueError("repeated requests require fixed counts")
        else:
            plus_sum, n = plus.ravel(), counts.ravel()
        if len(contexts) != len(n) or not all(isinstance(c, ShotContext) for c in contexts):
            raise ValueError("one ShotContext is required per circuit")
        request = self._next_request
        self._next_request += 1
        for context, k, shots in zip(contexts, plus_sum, n):
            self._entries.append(ShotRecord(request, context, int(shots), repetitions,
                                            int(shots) * repetitions, int(k)))
        return request

    def discard(self, request: int, reason: str) -> None:
        if not reason or not any(isinstance(e, ShotRecord) and e.request == request for e in self._entries):
            raise ValueError("discard needs an existing request and a reason")
        if any(isinstance(e, DiscardRecord) and e.request == request for e in self._entries):
            raise ValueError("request is already discarded")
        self._entries.append(DiscardRecord(request, reason))

    def summary(self) -> dict:
        discarded = {e.request for e in self._entries if isinstance(e, DiscardRecord)}
        stages = {}
        discarded_shots = 0
        for entry in self._entries:
            if isinstance(entry, ShotRecord):
                stages[entry.context.stage.value] = stages.get(entry.context.stage.value, 0) + entry.actual_shots
                if entry.request in discarded:
                    discarded_shots += entry.actual_shots
        return {"total_shots": self.total_shots, "stage_shots": stages,
                "discarded_shots": discarded_shots, "requests": self._next_request}

    def save(self, path: Path) -> None:
        with Path(path).open("x", encoding="utf-8") as file:
            for entry in self._entries:
                file.write(json.dumps({"kind": type(entry).__name__, **asdict(entry)}) + "\n")


def _draw_pauli(probability: ArrayLike, shots: ArrayLike, random: np.random.Generator,
                ledger: ShotLedger, contexts: tuple[ShotContext, ...] | None = None, *,
                repetitions: int = 1) -> ShotEstimate:
    """Private simulator primitive. Decision code receives only ShotEstimate."""
    p = probabilities(probability)
    n = shot_counts(shots, p.shape)
    if not isinstance(random, np.random.Generator):
        raise ValueError("random must be a NumPy Generator")
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    if contexts is None:
        contexts = tuple(ShotContext(example=i) for i in range(p.size))
    if len(contexts) != p.size or not all(isinstance(c, ShotContext) for c in contexts):
        raise ValueError("one ShotContext is required per circuit")
    shape = (repetitions,) + p.shape if repetitions > 1 else p.shape
    plus = random.binomial(n, p, size=shape)
    result = ShotEstimate(plus, np.broadcast_to(n, shape))
    ledger.record(result, contexts, repetitions=repetitions)
    return result

