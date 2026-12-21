"""Local split assignments, aggregate counts and fitted transform parameters."""

import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import sklearn

from .config import RunConfig
from .data import load_wdbc, preprocess, split_wdbc
from .partitions import Partition, partition
from .runs import code_version, reserve_folder


def _write_json(path, obj):
    with path.open("x", encoding="utf-8") as file:
        json.dump(obj, file, sort_keys=True, indent=2, allow_nan=False)
        file.write("\n")


def prepare_artifacts(config: RunConfig, root: Path, *, seed: int | None = None,
                      min_site_size: int = 10, max_attempts: int = 1000) -> list[Path]:
    if seed is not None and seed not in config.seeds:
        raise ValueError("seed must appear in the config")
    source = load_wdbc()
    audit = source.audit
    print(f"WDBC raw counts {audit['raw_counts']}, retained {audit['retained']}, "
          f"duplicate feature groups {audit['duplicate_feature_groups']}, "
          f"duplicate ID groups {audit['duplicate_id_groups']}")
    folders = []
    for current in config.seeds if seed is None else (seed,):
        split = split_wdbc(source, current)
        prepared = preprocess(source, split)
        if np.count_nonzero(prepared.validation.labels == 1) < config.proxy_examples:
            raise ValueError("insufficient malignant validation cases for configured proxy")
        allocations = {
            kind.value: partition(
                prepared.train, kind, current, config.clients, alpha=config.label_skew_alpha,
                min_site_size=min_site_size, max_attempts=max_attempts,
            ) for kind in Partition
        }
        identity = {
            "method": "data",
            "config": asdict(config),
            "seed": current,
            "min_site_size": min_site_size,
            "max_attempts": max_attempts,
            "code_version": code_version(),
        }
        folder = reserve_folder(root, identity)
        _write_json(folder / "indices.json", {
            "train": split.train.tolist(),
            "validation": split.validation.tolist(),
            "sealed_test": split.test.tolist(),
            "hospitals": {
                kind: [site.rows.indices.tolist() for site in allocation.hospitals]
                for kind, allocation in allocations.items()
            },
        })
        _write_json(folder / "transform.json", prepared.transform.metadata())
        with (folder / "distribution.csv").open("x", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["seed", "partition", "hospital", "malignant", "benign", "n", "p_i"])
            for kind, allocation in allocations.items():
                for number, site in enumerate(allocation.hospitals, start=1):
                    y = site.rows.labels
                    writer.writerow([current, kind, number, np.sum(y == 1), np.sum(y == -1),
                                     len(y), site.weight])
        _write_json(folder / "manifest.json", {
            **identity,
            "run_id": folder.name,
            "sklearn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "audit": audit,
            "train": len(split.train),
            "validation": len(split.validation),
            "validation_malignant": int(np.count_nonzero(prepared.validation.labels == 1)),
            "sealed_test": len(split.test),
            "partition_attempts": {k: a.attempts for k, a in allocations.items()},
        })
        folders.append(folder)
        print(f"seed {current}: train {len(split.train)}, validation {len(split.validation)}, "
              f"sealed test {len(split.test)} -> {folder}")
    return folders
