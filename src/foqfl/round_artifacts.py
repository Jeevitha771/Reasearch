"""Replayable artifacts for one round per selected method."""

from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import sys

from .config import Method, RunConfig, validate_seed
from .data import load_wdbc, preprocess, split_wdbc
from .federated import run_round
from .partitions import Partition, partition
from .randomness import Stream, rng
from .runs import code_version, reserve_folder


def save_rounds(config: RunConfig, root: Path, seed: int, *, method: str = "all",
                round_index: int = 0) -> list[Path]:
    validate_seed(seed)
    if seed not in config.seeds:
        raise ValueError("seed must appear in the config")
    methods = tuple(Method) if method == "all" else (Method(method),)
    source = load_wdbc()
    data = preprocess(source, split_wdbc(source, seed))
    hospitals = partition(data.train, Partition.DIRICHLET, seed, config.clients,
                          alpha=config.label_skew_alpha).hospitals
    theta = rng(seed, Stream.INITIALIZATION, 0).uniform(-0.5, 0.5, config.angles)
    folders = []
    for selected in methods:
        result = run_round(config, data, hospitals, theta, seed, selected, round_index=round_index)
        identity = {
            "experiment": "single_round", "config": asdict(config), "seed": seed,
            "round_index": round_index, "method": selected.value, "code_version": code_version(),
        }
        folder = reserve_folder(root, identity)
        manifest = {
            **identity, "run_id": folder.name, "partition": Partition.DIRICHLET.value,
            "initialization": "uniform[-0.5,0.5], initialization stream address (0,)",
            "interpreter": sys.executable, "python": sys.version,
            "versions": {pkg: version(pkg) for pkg in ("numpy", "scipy", "scikit-learn", "pennylane", "cvxpy", "clarabel")},
        }
        for name, value in (("manifest.json", manifest), ("round.json", result.summary)):
            with (folder / name).open("x", encoding="utf-8") as file:
                json.dump(value, file, sort_keys=True, indent=2, allow_nan=False)
                file.write("\n")
        result.ledger.save(folder / "shots.jsonl")
        folders.append(folder)
        print(f"{selected.value} seed {seed}, {result.summary['total_shots']} measured shots, "
              f"{result.summary['allocation']['status']} -> {folder}")
    return folders
