"""Recover figure inputs from the WDBC artifacts without running a circuit."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.datasets import load_breast_cancer

from foqfl.data import LabeledRows
from foqfl.evaluation import _audit_checkpoint, _initial
from foqfl.evaluation_protocol import canonical_digest, plan_config, planned_cells
from foqfl.federated import draw_round_batches
from foqfl.sampling import Stage

from .audit_result_sources import DEVELOPMENT, SPLITS
from .build_manuscript import ANALYSIS, PILOT, check, digest, encoded, file_bytes, read
from .check_evaluation import audit as audit_lock
from .package_pilot import MANIFEST_HASH
from .reconstruct_results import PANEL
from .report_training_pilot import audit_checkpoints


PANEL = Path(PANEL)
SHARD = PANEL / "primary"
CIRCUIT = Path("results/circuit/5015236b7e6809dbee278827/manifest.json")
METRICS = ("average_precision", "macro_f1", "malignant_recall")
METHODS = ("guarded_box", "uniform_reference", "practical_uniform")
STAGES = ("train_forward", "validation_direction", "pilot", "production")


def verify_hash(path, checksum):
    check(digest(file_bytes(path)) == checksum, f"figure input hash mismatch: {path}")


def training_sites(plan, run):
    """Validate the partition receipt and recover labels for its training rows."""
    policy = plan["split"]
    folder = SPLITS[policy["split_seed"]]
    receipt = read(folder / "indices.json")
    split = {"train": receipt["train"], "validation": receipt["validation"], "test": receipt["sealed_test"]}
    check({key: canonical_digest(rows) for key, rows in split.items()} == run["split_digests"],
          "split receipt differs from the locked split")
    grouped = receipt["hospitals"]["dirichlet"]
    check(policy["hospital_seed"] == policy["split_seed"]
          and sorted(row for site in grouped for row in site) == sorted(split["train"])
          and set(split["train"]).isdisjoint(split["validation"])
          and set(split["train"]).isdisjoint(split["test"])
          and [len(site) for site in grouped] == run["training_site_sizes"],
          "hospital receipt differs from the locked training partition")
    manifest = read(folder / "manifest.json")
    check(manifest["seed"] == policy["hospital_seed"]
          and manifest["config"]["label_skew_alpha"] == plan["config"]["label_skew_alpha"],
          "partition configuration does not match the frozen study")
    dataset = load_breast_cancer()
    check(dataset.target_names.tolist() == ["malignant", "benign"], "unexpected WDBC label mapping")
    # Only the training-row labels enter the reconstruction.
    sites = tuple(SimpleNamespace(rows=LabeledRows(
        np.asarray(rows), np.empty((len(rows), 0)), np.where(dataset.target[rows] == 0, 1, -1),
    )) for rows in grouped)
    with (folder / "distribution.csv").open(encoding="utf-8", newline="") as stream:
        distribution = [row for row in csv.DictReader(stream) if row["partition"] == "dirichlet"]
    check(len(distribution) == len(sites), "wrong number of hospitals in the distribution receipt")
    counts = []
    for i, (row, site) in enumerate(zip(distribution, sites, strict=True), start=1):
        labels = site.rows.labels
        malignant = int(np.count_nonzero(labels == 1))
        benign = len(labels) - malignant
        check((int(row["seed"]), int(row["hospital"]), int(row["malignant"]), int(row["benign"]), int(row["n"]))
              == (policy["hospital_seed"], i, malignant, benign, len(labels))
              and float(row["p_i"]) == len(labels) / len(split["train"]),
              "class counts disagree with the archived partition")
        counts.append({"hospital": i, "benign": benign, "malignant": malignant})
    return sites, counts, folder


def batch_loss(record, batches, config):
    """Estimate (f-y)^2/2 as twice the fraction of pairs that both disagree."""
    forward = {}
    for event in record["ledger"]:
        ctx = event.get("context", {})
        if ctx.get("stage") == Stage.TRAIN_FORWARD:
            forward[ctx["client"], ctx["example"]] = (event["actual_shots"], event["plus_counts"])
    row = record["round"]
    check(len(forward) == config.clients * config.batch_size, "missing training-forward shots")
    terms, positive_counts = [], []
    for client, batch in enumerate(batches):
        for example, label in enumerate(batch.labels):
            n, plus = forward[client, example]
            check(n > 1 and label in (-1, 1), "training loss needs signed labels and two or more shots")
            mismatches = n - plus if label == 1 else plus
            positive_counts.append(plus)
            terms.append(row["weights"][client] * 2 * mismatches * (mismatches - 1)
                         / (n * (n - 1) * config.batch_size))
    check(positive_counts == row["forward_positive_counts"], "forward counts disagree with the round summary")
    return sum(terms)


def allocation_heatmap(record, config):
    # Positive and negative parameter shifts both consume production shots.
    counts = np.zeros((config.clients, config.angles), dtype=int)
    for event in record["ledger"]:
        ctx = event.get("context", {})
        if ctx.get("stage") == Stage.PRODUCTION:
            counts[ctx["client"], ctx["angle"]] += event["actual_shots"]
    row = record["round"]
    scheduled = np.asarray(row["allocation"]["shots"]).reshape(config.clients, config.batch_size, config.angles, 2)
    check(np.array_equal(counts, scheduled.sum(axis=(1, 3)))
          and counts.sum() == row["actual_stage_shots"]["production"],
          "displayed allocation disagrees with the production ledger")
    return counts.tolist()


def locked_series(plan, sites):
    config = plan_config(plan)
    seeds = plan["shards"]["primary"]["seeds"]
    losses = {method: {} for method in METHODS}
    budgets = {method: set() for method in METHODS}
    allocation = {}
    expected_weights = (np.asarray([len(site.rows.labels) for site in sites])
                        / sum(len(site.rows.labels) for site in sites)).tolist()
    for seed, method in planned_cells(plan):
        theta = _initial(config, seed)
        series = []
        for index in range(config.rounds):
            path = SHARD / "training" / f"seed-{seed}" / method / f"round-{index:04d}.json"
            record = read(path)
            batch = draw_round_batches(config, sites, seed, index)
            # Match the original batch digest encoding used by the round writer.
            batch_digest = digest(json.dumps([item.indices.tolist() for item in batch]).encode())
            theta = _audit_checkpoint(record, config, seed, method, index, theta, batch_digest)
            row = record["round"]
            check(row["weights"] == expected_weights, "checkpoint hospital weights differ from the receipt")
            check("validation" not in record and "initial_validation" not in record, "unexpected locked validation data")
            stage = row["actual_stage_shots"]
            measured = (stage["train_forward"], stage["validation_forward"] + stage["validation_shift"],
                        stage["pilot"], stage["production"])
            budgets[method].add(measured)
            series.append(batch_loss(record, batch, config))
            if seed == min(seeds) and index == 0:
                allocation[method] = allocation_heatmap(record, config)
        losses[method][str(seed)] = series
    check(all(len(seen) == 1 for seen in budgets.values()), "per-round budget varied within a method")
    return {
        "seeds": seeds, "rounds": config.rounds, "loss": losses,
        "budget": {method: dict(zip(STAGES, next(iter(seen)), strict=True)) for method, seen in budgets.items()},
        "allocation": {"seed": min(seeds), "round_index": 0, "shots": allocation},
    }


def locked_confusion(plan, run):
    counts = {method: {} for method in METHODS}
    seeds = plan["shards"]["primary"]["seeds"]
    class_sizes = set()
    for seed in seeds:
        test = read(SHARD / "test-results" / f"seed-{seed}.json")
        for method in METHODS:
            arm = test["arms"][method]
            check(set(arm) == {"evaluation_cost", "metrics"}
                  and set(arm["metrics"]) == {*METRICS, "confusion", "score_ties_at_half"},
                  "test-result schema changed; reassess available prediction evidence")
            c = arm["metrics"]["confusion"]
            matrix = [[c["tn"], c["fp"]], [c["fn"], c["tp"]]]
            counts[method][str(seed)] = matrix
            class_sizes.add((sum(matrix[0]), sum(matrix[1])))
    check(len(class_sizes) == 1 and sum(next(iter(class_sizes))) == run["split_sizes"]["test"],
          "test confusion matrices differ in cohort or true class totals")
    return {"counts": counts, "seeds": seeds, "threshold": plan["evaluation"]["malignant_at_or_above"],
            "class_sizes": list(next(iter(class_sizes)))}


def validation_series(plan):
    anchor = PILOT.with_name("manifest.json")
    verify_hash(anchor, MANIFEST_HASH)
    pilot = read(anchor)["sources"]["wdbc_training_pilot"]
    for name, checksum in pilot["sha256"].items():
        verify_hash(DEVELOPMENT / name, checksum)
    manifest, summary = (read(DEVELOPMENT / name) for name in ("manifest.json", "summary.json"))
    check(summary["status"] == "complete" and summary["run_id"] == manifest["run_id"] == pilot["run_id"]
          and manifest["metric_scope"] == "exploratory_development_validation"
          and digest(file_bytes(DEVELOPMENT / "summary.json")) == plan["known_exploratory_results"]["source_sha256"],
          "wrong validation pilot")
    audit_checkpoints(DEVELOPMENT, manifest, summary)
    seeds, rounds = manifest["config"]["seeds"], manifest["config"]["rounds"]
    methods = tuple(summary["seeds"][str(seeds[0])]["arms"])
    validation = {method: {} for method in methods}
    for seed in seeds:
        for method in methods:
            points = summary["seeds"][str(seed)]["arms"][method]["validation_curve"]
            initial = read(DEVELOPMENT / f"seed-{seed}" / method / "round-0000.json")["initial_validation"]
            check(points[0] == {"updates": 0, **initial["metrics"]}
                  and [point["updates"] for point in points] == list(range(rounds + 1))
                  and initial["exact_settings"] == manifest["evaluation_size"],
                  "initial validation point or trajectory length does not match the pilot")
            validation[method][str(seed)] = {k: [point[k] for point in points] for k in METRICS}
    return {"seeds": seeds, "rounds": rounds, "validation_size": manifest["evaluation_size"], "metrics": validation}


def collect():
    audit_lock(PANEL)
    plan = read(PANEL / "protocol.json")["plan"]
    run = read(SHARD / "run-manifest.json")
    check(set(plan["eligible_methods"]) == set(METHODS), "locked panel methods changed")
    sites, counts, site_folder = training_sites(plan, run)
    series = locked_series(plan, sites)
    analysis = read(ANALYSIS / "manifest.json")
    verify_hash(SHARD / "completion-lock.json", analysis["completion_lock_sha256"])
    verify_hash(ANALYSIS / "summary.json", analysis["artifacts"]["summary.json"])
    directional = read(ANALYSIS / "summary.json")["fixed"]["directional"]
    inputs = [
        PANEL / "protocol.json", SHARD / "completion-lock.json", SHARD / "training-seal.json",
        SHARD / "run-manifest.json", site_folder / "indices.json", site_folder / "distribution.csv",
        site_folder / "manifest.json", ANALYSIS / "manifest.json", ANALYSIS / "summary.json",
        PILOT.with_name("manifest.json"), DEVELOPMENT / "manifest.json", DEVELOPMENT / "summary.json", CIRCUIT,
    ]
    # Hash the training labels without writing labels or example IDs into figure data.
    label_digest = digest(encoded([site.rows.labels.tolist() for site in sites]))
    return {
        **series, "validation": validation_series(plan), "directional": directional,
        "confusion": locked_confusion(plan, run), "hospitals": counts,
        "hospital_seed": plan["split"]["hospital_seed"], "alpha": plan["config"]["label_skew_alpha"],
    }, {path.as_posix(): digest(file_bytes(path)) for path in inputs}, label_digest
