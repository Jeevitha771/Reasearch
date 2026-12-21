"""Run or independently verify the Phase 19 fixed-state WDBC shot-budget sweep."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import gzip
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from foqfl.config import Method
from foqfl.data import load_wdbc
from foqfl.evaluation import _prepare, _records, canonical_batch_digest
from foqfl.evaluation_protocol import canonical_digest, environment, plan_config
from foqfl.federated import _audit_ledger, _expected_records, draw_round_batches, measure_round
from foqfl.fixed_states import _check_pairing, _interval_audit
from foqfl.gradients import SharedResidual, ShiftSamples, coefficients, estimate_gradient
from foqfl.protection import direction_from_samples, summarize_pilots
from foqfl.quantum import simulation_scope
from foqfl.runs import code_version
from foqfl.sampling import ShotEstimate, Stage
from foqfl.training import FALLBACKS

from .build_manuscript import check, digest, encoded, file_bytes, read
from .phase18_evidence import PANEL, SHARD


BUDGETS = (1000, 2000, 5000, 10000, 20000)
CHECKPOINTS = (0, 10, 29)
REPEATS = 10
METHODS = tuple(Method)
GUARD = Method.GUARDED
MATCHED = Method.UNIFORM_REFERENCE
PRACTICAL = Method.PRACTICAL_UNIFORM
HARM_EPSILON = 1e-12
OUTPUT = Path("results/phase19-sweep")


def sha(path):
    return digest(file_bytes(path))


def frozen_inputs():
    """Bind states and batches using only training artifacts and split receipts."""
    protocol = PANEL / "protocol.json"
    lock_path, seal_path, run_path = (SHARD / name for name in
                                    ("completion-lock.json", "training-seal.json", "run-manifest.json"))
    lock, seal, run = (read(path) for path in (lock_path, seal_path, run_path))
    check(sha(protocol) == lock["protocol_sha256"] == run["protocol_sha256"]
          and sha(seal_path) == lock["shard_file_hashes"]["training-seal.json"]
          and sha(run_path) == lock["shard_file_hashes"]["run-manifest.json"] == seal["run_manifest_sha256"]
          and canonical_digest(seal["checkpoint_hashes"]) == seal["training_sha256"],
          "frozen training provenance does not reconcile")
    plan = read(protocol)["plan"]
    base = plan_config(plan)
    split, data, hospitals = _prepare(plan, base, load_wdbc())
    frozen = {key: canonical_digest(getattr(split, key).tolist()) for key in ("train", "validation", "test")}
    check(frozen == run["split_digests"]
          and [len(site.rows.indices) for site in hospitals] == run["training_site_sizes"]
          and not np.intersect1d(split.test, data.train.indices).size
          and not np.intersect1d(split.test, data.validation.indices).size,
          "computed training and proxy inputs differ from the sealed split")
    configs = {budget: replace(base, shots_per_round=budget) for budget in BUDGETS}
    anchors = []
    for seed in base.seeds:
        for index in CHECKPOINTS:
            relative = f"training/seed-{seed}/{MATCHED}/round-{index:04d}.json"
            path = SHARD / relative
            identity = seal["checkpoint_hashes"][relative]
            check(sha(path) == identity, f"changed checkpoint {relative}")
            row = read(path)["round"]
            batch = canonical_batch_digest(base, hospitals, seed, index)
            check((seed, MATCHED, index, batch) == (row["seed"], row["method"], row["round_index"], row["batch_digest"]),
                  f"misidentified anchor {relative}")
            anchors.append({"seed": seed, "checkpoint": index, "source": path.as_posix(), "sha256": identity,
                            "batch_digest": batch, "theta": row["theta_old"], "weights": row["weights"]})
    manifest = {
        "phase": 19, "design": "paired fixed-state WDBC budget sweep",
        "runner_sha256": sha(Path(__file__)), "code_version": code_version(), "environment": environment(),
        "budgets": list(BUDGETS), "methods": list(METHODS), "repeats": REPEATS,
        "fixed_config": asdict(base), "anchors": anchors,
        "receipts_sha256": {path.as_posix(): sha(path) for path in (protocol, lock_path, seal_path, run_path)},
        "pool_sizes": {"train": len(data.train.indices), "proxy": len(data.validation.indices)},
        "test_scoring_calls": 0, "historical_anchor_rounds_reexecuted": 0,
        "overhead_rule": "hold forward, proxy and pilot counts fixed; spend residual budget on production",
        "timing_rule": "fresh scope per call; rotate method order; time scope plus measured round only",
    }
    return manifest, configs, data, hospitals


def chunk_path(root, anchor):
    return root / "states" / f"seed-{anchor['seed']}-round-{anchor['checkpoint']:02d}.json.gz"


def measurement_order(anchor, budget, repeat):
    offset = (anchor["seed"] + anchor["checkpoint"] + repeat + BUDGETS.index(budget)) % len(METHODS)
    return METHODS[offset:] + METHODS[:offset]


def measure_anchor(anchor, configs, data, hospitals):
    seed, index = anchor["seed"], anchor["checkpoint"]
    theta = np.asarray(anchor["theta"])
    records = []
    for budget, config in configs.items():
        for repeat in range(REPEATS):
            paired = {}
            for method in measurement_order(anchor, budget, repeat):
                started = perf_counter()
                with simulation_scope() as scope:
                    result = measure_round(scope.sampled, config, data, hospitals, theta, seed, method,
                                           round_index=index, replicate=repeat)
                    stats = scope.stats
                elapsed = perf_counter()-started
                check(stats.measurement_shots == result.ledger.total_shots == budget
                      and stats.diagnostic_settings == 0, "measured round or simulator accounting mismatch")
                paired[method] = result
                records.append({"budget": budget, "seconds": elapsed, "measured_shots": stats.measurement_shots,
                                "round": result.summary,
                                "ledger": [{"kind": type(entry).__name__, **asdict(entry)}
                                           for entry in result.ledger.entries]})
            _check_pairing(paired)
    batches = draw_round_batches(configs[BUDGETS[0]], hospitals, seed, index)
    x = np.concatenate([batch.angles for batch in batches])
    # The oracle runs after every allocation for the anchor and has no policy input.
    started = perf_counter()
    with simulation_scope() as scope:
        f = scope.exact.f(x, theta)
        shifted = scope.exact.shifted(x, theta)
        stats = scope.stats
    check(stats.measurement_shots == 0 and stats.diagnostic_settings == x.shape[0]*(1 + 2*theta.size),
          "offline diagnostic settings do not reconcile")
    exact = {"forward": f.tolist(), "shifted": shifted.tolist(),
             "labels": np.concatenate([batch.labels for batch in batches]).tolist(),
             "settings": stats.diagnostic_settings, "seconds": perf_counter()-started}
    return {"anchor": anchor, "exact": exact, "records": records}


def write_chunk(path, chunk):
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        work = Path(file.name)
    try:
        raw = json.dumps(chunk, separators=(",", ":"), allow_nan=False).encode()
        work.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
        check(not path.exists(), f"completed state already exists: {path}")
        os.replace(work, path)
    finally:
        work.unlink(missing_ok=True)


def read_chunk(path):
    return json.loads(gzip.decompress(file_bytes(path)))


def recorded_shots(ledger, stage, shape):
    values = [entry for entry in ledger if hasattr(entry, "context") and entry.context.stage == stage]
    return ShotEstimate(np.asarray([row.plus_counts for row in values]).reshape(shape),
                        np.asarray([row.actual_shots for row in values]).reshape(shape))


def audit_round(record, config, anchor, repeat, method, labels, client, shape):
    row = record["round"]
    budget, allocation = config.budget(method), row["allocation"]
    counts = np.asarray(allocation["shots"]).reshape(shape)
    check((row["seed"], row["round_index"], row["method"], row["replicate"])
          == (anchor["seed"], anchor["checkpoint"], method, repeat)
          and row["theta_old"] == anchor["theta"] and row["batch_digest"] == anchor["batch_digest"]
          and row["weights"] == anchor["weights"] and row["measurement_accounting"] == "actual"
          and not row["hypothetical"] and not row["allocation_cache_hit"]
          and row["planned_budget"] == asdict(budget) and counts.min() >= config.min_production_per_sign
          and list(budget.reference(anchor["checkpoint"])) == allocation["reference"],
          "misidentified or invalid saved decision")
    discarded = set()
    if method in (MATCHED, Method.TRACE_REFERENCE):
        discarded.update((Stage.VALIDATION_FORWARD, Stage.VALIDATION_SHIFT))
    if method == MATCHED or (method == GUARD and not row["direction"]["defined"]):
        discarded.add(Stage.PILOT)
    ledger = _records(record["ledger"])
    stages = _audit_ledger(SimpleNamespace(entries=ledger), _expected_records(config, budget, counts), discarded,
                           method, anchor["checkpoint"])
    check(stages == row["actual_stage_shots"]
          and (stages[Stage.TRAIN_FORWARD], stages[Stage.VALIDATION_FORWARD]+stages[Stage.VALIDATION_SHIFT],
               stages[Stage.PILOT], stages[Stage.PRODUCTION])
          == (budget.forward, budget.direction, budget.pilots, budget.production)
          and sum(stages.values()) == row["total_shots"] == record["budget"] == record["measured_shots"]
          == config.shots_per_round
          and sum(stages[stage] for stage in discarded) == row["discarded_shots"]
          and np.isfinite(record["seconds"]) and record["seconds"] > 0, "round ledger does not reconcile")
    forward = recorded_shots(ledger, Stage.TRAIN_FORWARD, labels.shape)
    residual = SharedResidual(forward, labels)
    production = recorded_shots(ledger, Stage.PRODUCTION, shape)
    check(row["forward_positive_counts"] == forward.plus_counts.tolist()
          and np.array_equal(production.shots, counts), "round counts differ from the ledger")
    gradient = estimate_gradient(residual, ShiftSamples(production, Stage.PRODUCTION), client, anchor["weights"])
    check(gradient.global_gradient.tolist() == row["gradient"], "recorded gradient differs from the ledger")
    return residual, ledger, counts


def audit_chunk(path, anchor, configs):
    document = read_chunk(path)
    check(document["anchor"] == anchor, f"changed anchor in {path}")
    expected = [(budget, repeat, method) for budget in BUDGETS for repeat in range(REPEATS)
                for method in measurement_order(anchor, budget, repeat)]
    records = document["records"]
    check(len(records) == len(expected), f"missing method/budget cells in {path}")
    exact = document["exact"]
    config = configs[BUDGETS[0]]
    shape = (config.clients*config.batch_size, config.angles, 2)
    f, shifted, labels = (np.asarray(exact[k]) for k in ("forward", "shifted", "labels"))
    check(f.shape == labels.shape == shape[:1] and shifted.shape == shape
          and np.all(np.abs(f) <= 1) and np.all(np.abs(shifted) <= 1)
          and set(labels) <= {-1, 1} and exact["settings"] == shape[0]*(1+2*shape[1]),
          "invalid exact diagnostic receipt")
    client = np.repeat(np.arange(config.clients), config.batch_size)
    c, _, _ = coefficients(client, anchor["weights"])
    g = (shifted[..., 0]-shifted[..., 1])/2
    target = np.sum((c*(f-labels))[:, None]*g, axis=0)
    common = {}
    for record in records:
        row = record["round"]
        if record["budget"] == BUDGETS[0] and row["method"] == GUARD:
            pilots = recorded_shots(_records(record["ledger"]), Stage.PILOT, shape)
            common[row["replicate"]] = (row["forward_positive_counts"], row["direction"], pilots.plus_counts.tolist())
    check(set(common) == set(range(REPEATS)), "missing paired stream anchors")
    rows, groups = [], {}
    for (budget, repeat, method), record in zip(expected, records, strict=True):
        residual, ledger, counts = audit_round(record, configs[budget], anchor, repeat, method, labels, client, shape)
        row = record["round"]
        direction = row["direction"]
        forward = residual.forward.plus_counts.tolist()
        pilot = (recorded_shots(ledger, Stage.PILOT, shape).plus_counts.tolist()
                 if row["planned_budget"]["pilots"] else None)
        expected_forward, expected_direction, expected_pilot = common[repeat]
        check(forward == expected_forward and (pilot is None or pilot == expected_pilot)
              and (direction is None or direction["unit"] == expected_direction["unit"]),
              "forward, proxy or pilot streams are unpaired")
        scale = ((c*residual.values)/2)[:, None, None]**2
        variance = scale*(1-shifted**2)/counts
        a = expected_direction["unit"]
        directional = None if a is None else float(np.sum(variance*np.array(a)[None, :, None]**2))
        forward_error = np.sum((c*(residual.forward.mean-f))[:, None]*g, axis=0)
        error = np.asarray(row["gradient"])-target
        audit = None
        if method == GUARD:
            n_proxy = config.proxy_examples
            proxy = SharedResidual(recorded_shots(ledger, Stage.VALIDATION_FORWARD, (n_proxy,)), np.ones(n_proxy))
            shifts = ShiftSamples(recorded_shots(ledger, Stage.VALIDATION_SHIFT, (n_proxy, config.angles, 2)),
                                  Stage.VALIDATION_SHIFT)
            saved = direction_from_samples(proxy, shifts, threshold=config.direction_threshold)
            check((None if saved.unit is None else saved.unit.tolist()) == a and saved.norm == direction["norm"]
                  and saved.measured_shots == direction["measured_shots"], "proxy direction differs from the ledger")
            pilots = ShiftSamples(recorded_shots(ledger, Stage.PILOT, shape), Stage.PILOT)
            summary = summarize_pilots(residual, pilots, client, anchor["weights"], saved)
            audit = _interval_audit(summary, shifted, saved.unit, row["allocation"])
        metric = {"budget": budget, "seed": anchor["seed"], "checkpoint": anchor["checkpoint"], "repeat": repeat,
                  "method": method.value, "mse": float(error @ error),
                  "conditional_mse": float(forward_error @ forward_error+np.sum(variance)),
                  "directional_variance": directional, "runtime_seconds": record["seconds"],
                  "stages": row["actual_stage_shots"], "discarded_shots": row["discarded_shots"],
                  "allocation_status": row["allocation"]["status"],
                  "fallback": row["allocation"]["status"] in FALLBACKS,
                  "at_reference": row["allocation"]["shots"] == row["allocation"]["reference"],
                  "interval_audit": audit}
        rows.append(metric)
        groups.setdefault((budget, repeat), {})[method] = metric
    for group in groups.values():
        for metric in group.values():
            for ref in (MATCHED, PRACTICAL):
                reference = group[ref]["directional_variance"]
                value = metric["directional_variance"]
                metric[f"increase_vs_{ref.value}"] = None if reference is None else value-reference > HARM_EPSILON
    return rows, exact["settings"], exact["seconds"]


def audit(root, manifest, configs):
    rows, settings, oracle_time, files = [], 0, 0., {}
    for anchor in manifest["anchors"]:
        path = chunk_path(root, anchor)
        one, n, seconds = audit_chunk(path, anchor, configs)
        rows.extend(one)
        settings += n
        oracle_time += seconds
        files[path.relative_to(root).as_posix()] = sha(path)
    check(set(root.glob("states/*.json.gz")) == {root / path for path in files}, "unexpected state artifacts")
    stages = Counter()
    for row in rows:
        stages.update(row["stages"])
    shots = sum(stages.values())
    check(shots == sum(BUDGETS)*len(manifest["anchors"])*REPEATS*len(METHODS), "sweep shot ledger mismatch")
    accounting = {"round_records": len(rows), "total_shots": shots, "stage_shots": dict(stages),
                  "discarded_shots": sum(row["discarded_shots"] for row in rows),
                  "summed_measured_round_seconds": sum(row["runtime_seconds"] for row in rows),
                  "offline_exact_settings": settings, "offline_exact_seconds": oracle_time,
                  "test_scoring_calls": 0, "state_file_sha256": files}
    return {"accounting": accounting, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "verify"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    manifest, configs, data, hospitals = frozen_inputs()
    root = args.output
    if args.command == "run":
        (root / "states").mkdir(parents=True, exist_ok=True)
        with (root / "writer.lock").open("x"):
            pass
        try:
            path = root / "manifest.json"
            if not path.exists():
                path.write_bytes(encoded(manifest))
            check(file_bytes(path) == encoded(manifest), "resume manifest differs")
            for anchor in manifest["anchors"]:
                path = chunk_path(root, anchor)
                if path.exists():
                    audit_chunk(path, anchor, configs)
                    print(f"Reused {path.name}", flush=True)
                    continue
                start = perf_counter()
                chunk = measure_anchor(anchor, configs, data, hospitals)
                write_chunk(path, chunk)
                audit_chunk(path, anchor, configs)
                print(f"Committed {path.name} ({len(chunk['records'])} rounds, {perf_counter()-start:.2f} s)",
                      flush=True)
            result = audit(root, manifest, configs)
            output = root / "verified.json"
            if not output.exists():
                with output.open("xb") as stream:
                    stream.write(encoded(result))
            check(file_bytes(output) == encoded(result), "saved sweep summary differs from audited measurements")
        finally:
            (root / "writer.lock").unlink()
    else:
        check(file_bytes(root / "manifest.json") == encoded(manifest), "saved protocol differs")
        result = audit(root, manifest, configs)
        check(file_bytes(root / "verified.json") == encoded(result), "saved sweep summary differs from audit")
    print(json.dumps({k: v for k, v in result["accounting"].items() if k != "state_file_sha256"}, indent=2))


if __name__ == "__main__":
    main()
