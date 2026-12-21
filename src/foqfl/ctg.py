"""One paired three-output CTG smoke round with audited measurement budgets."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .config import Budget, Method, validate_seed
from .ctg_circuit import (
    READOUTS, OutputSampler, check_ctg_derivatives, conditional_covariance, ctg_scopes,
    exact_outputs, per_class_metrics, targets,
)
from .ctg_data import CLASS_NAMES, CODES, FEATURES, UCI_SOURCE, load_ctg_csv, prepare_ctg, split_ctg, synthetic_ctg_csv
from .federated import _audit_ledger, _discard_stage, _expected_records, draw_round_batches
from .gradients import coefficients, estimate_gradient, sample_forward, sample_shifts
from .intervals import pauli_variance_interval, probability_interval
from .protection import normalize_direction
from .randomness import Stream, rng
from .runs import code_version, reserve_folder
from .sampling import ShotRecord, Stage
from .scheduler import allocate, robust_change
from .training import _commit


METHODS = (Method.GUARDED, Method.UNIFORM_REFERENCE, Method.PRACTICAL_UNIFORM)
ROUND_DELTA = .05


@dataclass(frozen=True)
class CTGConfig:
    total: int = 2000
    clients: int = 3
    batch_size: int = 1
    angles: int = 8
    forward_shots: int = 32
    proxy_examples: int = 2
    proxy_forward_shots: int = 16
    proxy_shots_per_sign: int = 3
    pilot_shots_per_sign: int = 4
    min_production_per_sign: int = 2
    learning_rate: float = .1

    def budget(self, method):
        if method not in METHODS or type(self.total) is not int:
            raise ValueError("invalid CTG method or noninteger budget")
        cells = len(READOUTS) * self.clients * self.batch_size * self.angles * 2
        forward = len(READOUTS) * self.clients * self.batch_size * self.forward_shots
        direction = len(READOUTS) * self.proxy_examples * (
            self.proxy_forward_shots + 2 * self.angles * self.proxy_shots_per_sign
        )
        pilots = cells * self.pilot_shots_per_sign
        if method == Method.PRACTICAL_UNIFORM:
            direction = pilots = 0
        production = self.total - forward - direction - pilots
        if production < cells * self.min_production_per_sign:
            raise ValueError(f"CTG {method} needs at least {forward + direction + pilots + cells * self.min_production_per_sign} shots")
        return Budget(cells, forward, direction, pilots, production)


def _measure_proxy(sampled, prepared, config, theta, seed, method):
    proxy = prepared.proxy
    labels = targets(proxy.labels)
    local = []
    for output, sampler in enumerate(sampled):
        common = dict(method=method.value, replicate=output)
        client = np.zeros(len(proxy.labels), dtype=int)
        residual = sample_forward(sampler, proxy.angles, theta, labels[:, output],
                                  config.proxy_forward_shots, client, seed,
                                  stage=Stage.VALIDATION_FORWARD, **common)
        measured = sample_shifts(sampler, proxy.angles, theta, config.proxy_shots_per_sign, client, seed,
                                 stage=Stage.VALIDATION_SHIFT, **common).measurements.mean
        local.append(np.mean(residual.values[:, None] * (measured[..., 0] - measured[..., 1]) / 2, axis=0))
    return normalize_direction(np.sum(local, axis=0))


def _allocate(config, method, sampled, batch, theta, seed, residuals, direction, budget):
    x, _, client, weights = batch
    scale, _, _ = coefficients(client, weights)
    scale = ((scale[None, :] * np.stack([item.values for item in residuals])) / 2)[:, :, None, None] ** 2
    reference = np.asarray(budget.reference(0))
    bounds = None
    if budget.pilots:
        pilot = [
            sample_shifts(sampler, x, theta, config.pilot_shots_per_sign, client, seed,
                          method=method.value, replicate=output, stage=Stage.PILOT).measurements
            for output, sampler in enumerate(sampled)
        ]
    if method == Method.GUARDED:
        observed = np.stack([item.mean for item in pilot])
        point = scale * (1 - observed**2)
        if direction.defined:
            k = np.stack([item.plus_counts for item in pilot])
            m = np.stack([item.shots for item in pilot])
            interval = pauli_variance_interval(probability_interval(k, m, ROUND_DELTA / budget.cells))
            projected = scale * direction.unit[None, None, :, None]**2
            bounds = (projected * interval.lower).ravel(), (projected * interval.upper).ravel()
        result = allocate(
            point.ravel(), budget.production, reference=reference, minimum=config.min_production_per_sign,
            lower=None if bounds is None else bounds[0], upper=None if bounds is None else bounds[1],
            direction_defined=direction.defined,
        )
        if bounds is not None and robust_change(result.shots, reference, *bounds) > result.guard_tolerance:
            raise RuntimeError("CTG guard score exceeded its tolerance")
    else:
        result = allocate(np.zeros(budget.cells), budget.production, reference=reference,
                          minimum=config.min_production_per_sign, mode="uniform")
    return result, scale, bounds


def measure_round(scopes, config, prepared, batch, theta, seed, method):
    budget = config.budget(method)
    x, labels, client, weights = batch
    signed = targets(labels)
    sampled = [OutputSampler(scope.new_sampler(), out) for out, scope in enumerate(scopes)]
    residuals = [
        sample_forward(sampler, x, theta, signed[:, output], config.forward_shots, client, seed,
                       method=method.value, replicate=output)
        for output, sampler in enumerate(sampled)
    ]
    direction = _measure_proxy(sampled, prepared, config, theta, seed, method) if budget.direction else None
    result, scale, bounds = _allocate(config, method, sampled, batch, theta, seed, residuals, direction, budget)
    counts = result.shots.reshape(len(READOUTS), len(x), config.angles, 2)
    if counts.sum() != budget.production or counts.min() < config.min_production_per_sign:
        raise RuntimeError("CTG allocation did not meet the integer budget")

    totals, gradients, discarded_shots = {}, [], 0
    for out, (sampler, residual, allocation) in enumerate(zip(sampled, residuals, counts, strict=True)):
        discarded = set()
        if method == Method.UNIFORM_REFERENCE:
            discarded.update((Stage.VALIDATION_FORWARD, Stage.VALIDATION_SHIFT, Stage.PILOT))
        if method == Method.GUARDED and not direction.defined:
            discarded.add(Stage.PILOT)
        for stage in sorted(discarded):
            _discard_stage(sampler.ledger, stage, "stage outcomes unused by CTG allocation")

        measured = sample_shifts(sampler, x, theta, allocation, client, seed, method=method.value, replicate=out)
        if not np.array_equal(measured.measurements.shots, allocation):
            raise RuntimeError("CTG production counts differ from the allocation")
        if any(row.context.output != out for row in sampler.ledger.entries if isinstance(row, ShotRecord)):
            raise RuntimeError("CTG shot output is mislabeled")
        stage_totals = _audit_ledger(sampler.ledger, _expected_records(config, budget, allocation),
                                     discarded, method, 0)
        for stage, n in stage_totals.items():
            totals[stage] = totals.get(stage, 0) + n
        gradients.append(estimate_gradient(residual, measured, client, weights).global_gradient)
        discarded_shots += sampler.ledger.summary()["discarded_shots"]
    expected = (budget.forward, budget.direction, budget.pilots, budget.production)
    actual = (totals["train_forward"], totals["validation_forward"] + totals["validation_shift"],
              totals["pilot"], totals["production"])
    if actual != expected or sum(totals.values()) != config.total:
        raise RuntimeError("CTG three-output ledger did not reconcile")
    gradient = np.sum(gradients, axis=0)
    return {
        "method": method, "total_shots": sum(totals.values()), "actual_stage_shots": totals,
        "discarded_shots": discarded_shots, "production_counts": result.shots.tolist(),
        "matched_uniform_counts": result.reference.tolist(),
        "status": result.status, "reason": result.reason, "guard_score": result.worst_change,
        "guard_tolerance": result.guard_tolerance, "guard_direction_defined": direction is not None and direction.defined,
        "output_forward_plus_counts": [residual.forward.plus_counts.tolist() for residual in residuals],
    }, tuple(sampler.ledger for sampler in sampled), theta - config.learning_rate * gradient, gradient, scale, bounds, direction


def _offline_diagnostics(batch, theta, prepared, results):
    x, labels, client, weights = batch
    started = perf_counter()
    with ctg_scopes() as scopes:
        shifted = np.stack([scope.exact.shifted(x, theta) for scope in scopes])
        f = exact_outputs(scopes, x, theta)
        c, _, _ = coefficients(client, weights)
        derivative = ((shifted[..., 0] - shifted[..., 1]) / 2).transpose(1, 0, 2)
        exact_gradient = np.sum((c[:, None] * (f - targets(labels)))[..., None] * derivative, axis=(0, 1))
        for row, _, updated, gradient, scale, bounds, direction in results:
            counts = np.asarray(row["production_counts"]).reshape(shifted.shape)
            reference = np.asarray(row["matched_uniform_counts"]).reshape(shifted.shape)
            covariance = conditional_covariance(scale, shifted, counts)
            row["offline_trace"] = float(np.trace(covariance))
            row["offline_gradient_squared_error"] = float(np.sum((gradient - exact_gradient)**2))
            if direction is not None and direction.defined:
                reference_covariance = conditional_covariance(scale, shifted, reference)
                change = float(direction.unit @ (covariance - reference_covariance) @ direction.unit)
                row["offline_directional_change"] = change
                if bounds is not None:
                    truth = scale * (1 - shifted**2) * direction.unit[None, None, :, None]**2
                    covered = np.all((truth.ravel() >= bounds[0] - 1e-14) & (truth.ravel() <= bounds[1] + 1e-14))
                    row["offline_box_covered"] = bool(covered)
                    if covered and change > row["guard_score"] + row["guard_tolerance"] + 1e-14:
                        raise RuntimeError("CTG exact projected variance exceeded the certified bound")
            scores = (1 + exact_outputs(scopes, prepared.validation.angles, updated)) / 2
            row["development_metrics"] = per_class_metrics(prepared.validation.labels, scores)
        exact_settings = sum(scope.stats.diagnostic_settings for scope in scopes)
    return {"exact_settings": exact_settings, "offline_seconds": perf_counter() - started}


def save_ctg_smoke(root: Path, *, seed: int, total: int, csv_path=None, group_column=None):
    validate_seed(seed)
    config = CTGConfig(total=total)
    budgets = {method: asdict(config.budget(method)) for method in METHODS}
    identity = {
        "experiment": "ctg_three_output_smoke", "seed": seed, "config": asdict(config),
        "mode": "synthetic_fixture" if csv_path is None else "local_ctg_csv",
        "code_version": code_version(), "group_column": group_column,
    }
    if csv_path is None:
        content = synthetic_ctg_csv()
        with TemporaryDirectory() as temp:
            fixture = Path(temp) / "synthetic_ctg.csv"
            fixture.write_bytes(content)
            data = load_ctg_csv(fixture, group_column=group_column)
    else:
        data = load_ctg_csv(Path(csv_path), group_column=group_column)
    identity["input_sha256"] = data.audit["sha256"]
    split = split_ctg(data, seed)
    prepared = prepare_ctg(data, split, seed)
    output = reserve_folder(root, identity)
    if csv_path is None:
        (output / "synthetic_ctg.csv").write_bytes(content)

    _commit(output / "manifest.json", {
        **identity, "run_id": output.name, "source": UCI_SOURCE, "features": FEATURES,
        "classes": dict(zip(CODES, CLASS_NAMES)), "readout_wires": READOUTS, "family_failure_rate": ROUND_DELTA,
        "per_cell_failure_rate": ROUND_DELTA / config.budget(Method.GUARDED).cells,
        "budgets": budgets, "test_sealed": True,
        "real_evaluation": "pending" if csv_path is None else "development_smoke",
        "versions": {p: version(p) for p in ("numpy", "scikit-learn", "pennylane", "scipy", "cvxpy", "clarabel")},
    })
    _commit(output / "data-audit.json", {
        **data.audit, "split_sizes": {k: len(v) for k, v in asdict(split).items()},
        "site_sizes": [len(site.rows.labels) for site in prepared.hospitals],
        "validation_evaluation_size": len(prepared.validation.labels),
        "pathological_proxy_size": len(prepared.proxy.labels),
        "transform_fit_rows": prepared.transform.metadata()["n_fit"], "transform_fit_split": "train",
    })
    theta = rng(seed, Stream.INITIALIZATION, 14).uniform(-.5, .5, 8)
    batches = draw_round_batches(config, prepared.hospitals, seed, 0)
    batch = (np.concatenate([part.angles for part in batches]), np.concatenate([part.labels for part in batches]),
             np.repeat(np.arange(config.clients), config.batch_size),
             np.array([hospital.weight for hospital in prepared.hospitals]))
    with ctg_scopes() as scopes:
        results = [measure_round(scopes, config, prepared, batch, theta, seed, method) for method in METHODS]
        training_shots = sum(scope.stats.measurement_shots for scope in scopes)
        if training_shots != len(METHODS) * total or any(scope.stats.diagnostic_settings for scope in scopes):
            raise RuntimeError("CTG simulator and ledger accounting disagree")
    baseline_counts = results[0][0]["output_forward_plus_counts"]
    if any(row["output_forward_plus_counts"] != baseline_counts for row, *_ in results):
        raise RuntimeError("CTG forward draws were not paired")
    diagnostics = _offline_diagnostics(batch, theta, prepared, results)
    for row, ledgers, *_ in results:
        for out, ledger in enumerate(ledgers):
            ledger.save(output / f"{row['method']}-output-{out}.jsonl")
    _commit(output / "summary.json", {
        "status": "passed", "mode": identity["mode"], "total_measured_shots": training_shots,
        "derivative_checks": check_ctg_derivatives(seed), "offline_smoke": diagnostics,
        "arms": {row["method"]: row for row, *_ in results},
    })
    return output
