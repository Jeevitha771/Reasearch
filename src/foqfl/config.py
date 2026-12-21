"""Strict, fully specified run inputs and planned per-round costs."""

from dataclasses import dataclass, fields
from enum import StrEnum
from math import isfinite
from pathlib import Path

import yaml


class Method(StrEnum):
    GUARDED = "guarded_box"
    UNIFORM_REFERENCE = "uniform_reference"
    TRACE_REFERENCE = "trace_reference"
    PRACTICAL_TRACE = "practical_trace"
    PRACTICAL_UNIFORM = "practical_uniform"


class AdaptiveMethod(StrEnum):
    COORDINATE_EMA = "coordinate_ema"
    WITHIN_CLIENT = "within_client_trace"


class BaselineMethod(StrEnum):
    STATIC_WEIGHTED = "static_weighted"
    REGULARIZED_TRACE_REFERENCE = "regularized_trace_reference"
    PRACTICAL_REGULARIZED_TRACE = "practical_regularized_trace"


@dataclass(frozen=True)
class Budget:
    cells: int
    forward: int
    direction: int
    pilots: int
    production: int

    def reference(self, round_index: int) -> tuple[int, ...]:
        """Balanced counts in fixed cell order, rotating extras from round zero."""
        if type(round_index) is not int or round_index < 0:
            raise ValueError("round_index must be a nonnegative integer")
        base, extra = divmod(self.production, self.cells)
        start = (round_index * extra) % self.cells
        return tuple(base + int((i - start) % self.cells < extra) for i in range(self.cells))


def validate_seed(seed: int) -> None:
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")


@dataclass(frozen=True)
class RunConfig:
    dataset: str
    clients: int
    batch_size: int
    qubits: int
    angles: int
    rounds: int
    seeds: tuple[int, ...]
    label_skew_alpha: float
    learning_rate: float
    shots_per_round: int
    forward_shots: int
    proxy_examples: int
    proxy_forward_shots: int
    proxy_shots_per_sign: int
    direction_threshold: float
    pilot_shots_per_sign: int
    min_production_per_sign: int

    def __post_init__(self) -> None:
        if self.dataset != "wdbc":
            raise ValueError("dataset must be wdbc")
        if not isinstance(self.seeds, tuple) or not self.seeds:
            raise ValueError("seeds must be a nonempty sequence")
        for seed in self.seeds:
            validate_seed(seed)
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be distinct")
        for field in fields(self):
            value = getattr(self, field.name)
            if field.type is int and (type(value) is not int or value < 1):
                raise ValueError(f"{field.name} must be a positive integer")
            if field.type is float and (
                type(value) not in (int, float) or value <= 0 or not isfinite(value)
            ):
                raise ValueError(f"{field.name} must be positive and finite")
        if self.min_production_per_sign < 2:
            raise ValueError("min_production_per_sign must be at least 2")
        # The matched methods have the largest overhead. Validate the whole suite.
        self.budget(Method.GUARDED)

    def budget(self, method: Method | AdaptiveMethod | BaselineMethod) -> Budget:
        if method in (AdaptiveMethod.COORDINATE_EMA, BaselineMethod.STATIC_WEIGHTED):
            method = Method.PRACTICAL_UNIFORM
        elif method == BaselineMethod.REGULARIZED_TRACE_REFERENCE:
            method = Method.TRACE_REFERENCE
        elif method == BaselineMethod.PRACTICAL_REGULARIZED_TRACE:
            method = Method.PRACTICAL_TRACE
        elif method == AdaptiveMethod.WITHIN_CLIENT:
            method = Method.PRACTICAL_TRACE
        else:
            method = Method(method)
        examples = self.clients * self.batch_size
        cells = examples * self.angles * 2
        forward = examples * self.forward_shots
        pilots = cells * self.pilot_shots_per_sign
        direction = self.proxy_examples * (
            self.proxy_forward_shots + 2 * self.angles * self.proxy_shots_per_sign
        )
        if method in (Method.PRACTICAL_TRACE, Method.PRACTICAL_UNIFORM):
            direction = 0
        if method == Method.PRACTICAL_UNIFORM:
            pilots = 0
        overhead = forward + direction + pilots
        minimum = overhead + cells * self.min_production_per_sign
        if self.shots_per_round < minimum:
            raise ValueError(f"{method} requires at least {minimum} shots per round")
        return Budget(cells, forward, direction, pilots, self.shots_per_round - overhead)


class _UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError("duplicate config key")
        return mapping


def load_config(path: str | Path) -> RunConfig:
    try:
        data = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_UniqueLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in {path}") from exc
    if not isinstance(data, dict) or not all(isinstance(k, str) for k in data):
        raise ValueError("config must be a mapping with string keys")
    keys = {field.name for field in fields(RunConfig)}
    if missing := keys - data.keys():
        raise ValueError(f"missing keys: {sorted(missing)}")
    if unknown := data.keys() - keys:
        raise ValueError(f"unknown keys: {sorted(unknown)}")
    if not isinstance(data["seeds"], list):
        raise ValueError("seeds must be a list")
    data["seeds"] = tuple(data["seeds"])
    return RunConfig(**data)
