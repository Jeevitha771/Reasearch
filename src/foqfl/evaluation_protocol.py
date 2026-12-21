"""Freeze and check the bounded WDBC holdout evaluation protocol."""

from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from shutil import disk_usage

from .config import Method, RunConfig, load_config
from .runs import code_version, reserve_folder
from .training import _commit, _read


TRAINING_SEEDS = tuple(range(101, 111))
EVALUATION_SEEDS = tuple(range(15001, 15011))
SPLIT_SEED = 11
METHODS = (Method.GUARDED, Method.UNIFORM_REFERENCE, Method.PRACTICAL_UNIFORM)
SHARD = "primary"
METRICS = ("average_precision", "malignant_recall", "macro_f1")
PRIMARY_BASELINE = Method.PRACTICAL_UNIFORM
EVALUATION_SHOTS = 1024
DEVELOPMENT = Path("results/training/107fcea5b4c4f8dd/80096ebdb661d471186d4c7d")
PILOT_REPORT = Path("results/pilot-report/107fcea5b4c4f8dd/summary.json")


def digest(path: Path):
    return sha256(path.read_bytes()).hexdigest()


def canonical_digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()


def environment():
    return {"python": platform.python_version(),
            **{p: version(p) for p in ("numpy", "scipy", "scikit-learn", "pennylane", "cvxpy", "clarabel")}}


def plan_config(plan):
    return RunConfig(**{**plan["config"], "seeds": tuple(plan["config"]["seeds"])})


def freeze_panel(config_path: Path, root: Path) -> Path:
    input_config = load_config(config_path)
    if (input_config.seeds != (11, 22, 33) or input_config.rounds != 30
            or input_config.shots_per_round != 2000 or input_config.pilot_shots_per_sign != 8):
        raise ValueError("the primary evaluation requires the documented development pilot configuration")
    dev = _read(DEVELOPMENT / "summary.json")
    dev_manifest = _read(DEVELOPMENT / "manifest.json")
    if (dev["status"] != "complete"
            or canonical_digest(asdict(input_config)) != canonical_digest(dev_manifest["config"])):
        raise ValueError("the pilot config does not match the completed development run")
    report = _read(PILOT_REPORT)
    development_means = report["fixed"]["mean_mse"]
    config = replace(input_config, seeds=TRAINING_SEEDS)
    packages = environment()
    plan = {
        "schema": 1, "experiment": "paired_wdbc_holdout",
        "config": asdict(config), "config_sha256": digest(config_path),
        "code_version": code_version(), "environment": packages,
        "shards": {SHARD: {"methods": list(METHODS), "seeds": list(TRAINING_SEEDS)}},
        "eligible_methods": list(METHODS), "evaluation_seeds": dict(zip(map(str, TRAINING_SEEDS), EVALUATION_SEEDS)),
        "split": {
            "dataset": "scikit-learn WDBC public benchmark", "split_seed": SPLIT_SEED,
            "hospital_seed": SPLIT_SEED, "validation_pool_seed": SPLIT_SEED,
            "strategy": "fixed phase-08 seed-11 stratified 70/15/15 after the existing duplicate audit",
            "preprocessing": "standardization, PCA and ranges fitted on training rows only",
            "validation_pool": "phase-08 split after reserving 60 development metric rows",
            "pairing": "same cohort, sites, initial parameters and round batches within a seed",
            "limitation": "holdout was sealed for split 11 and may overlap development in splits 22 and 33",
        },
        "training": {
            "budget_per_round_by_method": {m: asdict(config.budget(m)) for m in METHODS},
            "early_stopping": False, "checkpoint_selection": "final update at round 30 for every eligible method",
            "guard_fallback": "retain scheduler reference fallbacks and their actual costs",
            "preparation": "three simulated Dirichlet sites, one row per site, training size weights",
        },
        "evaluation": {
            "stage": "one finite-shot final readout on every held-out row after the training seal",
            "shots_per_row": EVALUATION_SHOTS, "rng_stream": "FINAL_EVALUATION", "rng_address": [0],
            "rng_pairing": "same independent evaluation seed and row order for the three methods within each seed",
            "score": "(1+f_hat)/2", "malignant_at_or_above": 0.5,
            "primary": {"metric": "average_precision", "estimator": "mean seed-level paired difference",
                        "contrast": [Method.GUARDED, PRIMARY_BASELINE]},
            "secondary_metrics": ["malignant_recall", "macro_f1"],
            "secondary_contrast": [Method.GUARDED, Method.UNIFORM_REFERENCE],
            "uncertainty": "two-sided 95% paired Student t intervals across training seeds, conditional on one cohort",
            "reports": "aggregate metrics, costs and timings only, no held-out rows, labels or predictions",
        },
        "selection_rules": {
            "methods": "guarded, equal production and equal all-in cost controls for the primary research comparison",
            "hyperparameters": "reuse the documented development pilot without a new search",
            "exclusions": ["trace-only arms", "classical", "optional adaptive and noisy variants", "synthetic CTG"],
            "exclusion_reason": "bounded primary comparison of the original guard and its two required uniform references",
            "seed_or_case_exclusions": "none after the existing data audit",
            "failed_cell": "pause this shard, retain committed work, retry same seed and config only",
            "unlock": "audit and seal all planned training cells before any test scoring",
            "completion": "all frozen primary cells evaluated, results hash-locked, no retuning on this holdout",
        },
        "known_exploratory_results": {
            "relationship": "prospective freeze for this holdout evaluation after prior development",
            "development_seeds": [11, 22, 33], "source_summary": DEVELOPMENT.as_posix() + "/summary.json",
            "source_sha256": digest(DEVELOPMENT / "summary.json"), "phase_09_summary": PILOT_REPORT.as_posix(),
            "phase_09_sha256": digest(PILOT_REPORT),
            "shared_state_guarded_mse": development_means["guarded_box"],
            "shared_state_practical_uniform_mse": development_means["practical_uniform"],
            "guarded_vs_practical_dev_ap": [0., -0.0071062838319227994, 0.],
            "optional_noisy_development": "phase 13 measured one-factor stress results, no noisy arm selected",
        },
    }

    # Estimate from saved development time and bytes, without touching test data.
    rounds = len(TRAINING_SEEDS) * len(METHODS) * config.rounds
    dev_arms = [arm for seed in dev["seeds"].values() for arm in seed["arms"].values()]
    dev_rounds = sum(arm["rounds_completed"] for arm in dev_arms)
    dev_seconds = sum(arm["training_seconds"] for arm in dev_arms)
    dev_validation = sum(arm["validation_seconds"] for arm in dev_arms)
    checkpoint_bytes = max(path.stat().st_size for path in DEVELOPMENT.glob("seed-*/*/round-*.json"))
    expected_train = dev_seconds / dev_rounds * rounds
    # Use the dev validation timing per endpoint, scaled by a generous row factor.
    expected_test = dev_validation / (dev_rounds + len(dev_arms)) * len(TRAINING_SEEDS) * len(METHODS) * 2
    estimated_bytes = 2 * (checkpoint_bytes * rounds + 1_000_000)
    root.mkdir(parents=True, exist_ok=True)
    free = disk_usage(root).free
    if free < estimated_bytes:
        raise OSError("insufficient disk for the frozen primary panel")
    output = reserve_folder(root, plan)
    _commit(output / "preflight.json", {
        "planned_training_rounds": rounds, "development_training_rounds": dev_rounds,
        "development_training_seconds": dev_seconds, "measured_checkpoint_max_bytes": checkpoint_bytes,
        "estimate_training_and_scoring_seconds": expected_train + expected_test,
        "estimate_with_threefold_io_margin_seconds": 3 * (expected_train + expected_test),
        "estimated_storage_with_margin_bytes": estimated_bytes, "free_bytes": free,
    })
    _commit(output / "protocol.json", {
        "panel_id": output.name, "frozen_utc": datetime.now(timezone.utc).isoformat(), "plan": plan,
    })
    return output


def load_protocol(panel: Path, *, verify_environment=False):
    doc = _read(panel / "protocol.json")
    plan = doc["plan"]
    if (plan["experiment"] != "paired_wdbc_holdout" or plan["schema"] != 1
            or doc["panel_id"] != panel.name or canonical_digest(plan)[:24] != panel.name):
        raise ValueError("protocol does not match its frozen content identity")
    if verify_environment and (plan["code_version"] != code_version() or plan["environment"] != environment()):
        raise ValueError("source or dependencies changed since the protocol freeze")
    return plan


def planned_cells(plan):
    spec = plan["shards"][SHARD]
    return [(seed, Method(method)) for seed in spec["seeds"] for method in spec["methods"]]
