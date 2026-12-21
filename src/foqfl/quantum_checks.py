"""Offline circuit diagnostics on synthetic angles, without data or scheduling."""

from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pennylane as qml

from .config import validate_seed
from .quantum import RING, READOUT, ReadoutNoise, ansatz, simulation_scope, squared_loss
from .randomness import Stream, rng
from .runs import code_version, reserve_folder


def light_cone_norms(theta: np.ndarray) -> np.ndarray:
    """Frobenius norms of [Y_j,O]/2 at each trainable rotation going backwards."""
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (8,) or not np.isfinite(theta).all():
        raise ValueError("theta must be finite with shape (8,)")
    wires = list(range(4))
    with qml.queuing.AnnotatedQueue() as queue:
        ansatz(np.zeros(4), theta)
    operations = qml.tape.QuantumScript.from_queue(queue).operations
    observable = qml.matrix(qml.PauliZ(READOUT), wire_order=wires)
    angles = {4 + wire: wire for wire in wires} | {12 + wire: 4 + wire for wire in wires}
    norms = np.zeros(8)
    for position in reversed(range(len(operations))):
        op = operations[position]
        if position in angles:
            generator = qml.matrix(qml.PauliY(op.wires[0]), wire_order=wires)
            norms[angles[position]] = np.linalg.norm(
                (generator @ observable - observable @ generator) / 2
            )
        unitary = qml.matrix(op, wire_order=wires)
        observable = unitary.conj().T @ observable @ unitary
    return norms


def circuit_report(seed: int = 11, cases: int = 12, repeats: int = 5) -> dict:
    validate_seed(seed)
    if type(cases) is not int or cases < 2 or type(repeats) is not int or repeats < 1:
        raise ValueError("cases must be at least 2 and repeats must be positive")
    random = rng(seed, Stream.INITIALIZATION, 2)
    x = random.uniform(-np.pi, np.pi, (cases, 4))
    theta = random.uniform(-np.pi, np.pi, (cases, 8))
    labels = np.where(np.arange(cases) % 2 == 0, 1, -1)
    step, tolerance = 1e-6, 1e-5
    checks = []
    for flip in (0.0, 0.17):
        noise = ReadoutNoise(flip)
        with simulation_scope() as scope:
            gradient = scope.exact.gradient(x, theta, noise=noise)
            loss_gradient = scope.exact.loss_gradient(x, theta, labels, noise=noise)
            difference = np.empty_like(gradient)
            loss_difference = np.empty_like(gradient)
            for angle in range(8):
                plus, minus = theta.copy(), theta.copy()
                plus[:, angle] += step
                minus[:, angle] -= step
                fp = scope.exact.f(x, plus, noise=noise)
                fm = scope.exact.f(x, minus, noise=noise)
                difference[:, angle] = (fp - fm) / (2 * step)
                loss_difference[:, angle] = (
                    squared_loss(fp, labels) - squared_loss(fm, labels)
                ) / (2 * step)
            checks.append({
                "readout_flip": flip,
                "max_f_gradient_error": float(np.max(np.abs(gradient - difference))),
                "max_loss_gradient_error": float(np.max(np.abs(loss_gradient - loss_difference))),
                "per_angle_max_abs_derivative": np.max(np.abs(gradient), axis=0).tolist(),
                "stats": asdict(scope.stats),
            })
    cone = np.stack([light_cone_norms(row) for row in theta])
    # Benchmark a two-example batch, including one f and all shifted expectations.
    times, cold_stats, warm_stats = [], [], []
    for _ in range(repeats):
        with simulation_scope() as scope:
            start = perf_counter()
            scope.exact.loss_gradient(x[:2], theta[:2], labels[:2])
            times.append(perf_counter() - start)
            cold_stats.append(asdict(scope.stats))
            scope.exact.loss_gradient(x[:2], theta[:2], labels[:2])
            warm_stats.append(asdict(scope.stats))
    passed = (
        all(item["max_f_gradient_error"] < tolerance and item["max_loss_gradient_error"] < tolerance
            and min(item["per_angle_max_abs_derivative"]) > 1e-3 for item in checks)
        and np.all(np.max(cone, axis=0) > 1e-3)
    )
    return {
        "status": "passed" if passed else "failed",
        "synthetic_cases": cases,
        "finite_difference_step": step,
        "absolute_tolerance": tolerance,
        "checks": checks,
        "light_cone_per_angle_max_commutator_norm": np.max(cone, axis=0).tolist(),
        "benchmark": {
            "examples": 2,
            "operation": "exact loss gradient, independent cold scopes then one warm repeat each",
            "repeats": repeats,
            "elapsed_seconds": times,
            "median_seconds": float(np.median(times)),
            "cold_stats": cold_stats,
            "after_warm_stats": warm_stats,
        },
    }


def save_circuit_report(root: Path, seed: int = 11, cases: int = 12, repeats: int = 5) -> Path:
    report = circuit_report(seed, cases, repeats)
    identity = {
        "method": "circuit_check",
        "seed": seed,
        "cases": cases,
        "repeats": repeats,
        "code_version": code_version(),
    }
    folder = reserve_folder(root, identity)
    manifest = {
        **identity,
        "run_id": folder.name,
        "environment": {
            "python": sys.version,
            "interpreter": sys.executable,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "numpy": np.__version__,
            "pennylane": version("pennylane"),
        },
        "ansatz": {"qubits": 4, "angles": 8, "encoding": "RY", "layers": 2,
                   "rotations": "independent RY per wire per layer", "ring": RING,
                   "readout": f"Z({READOUT})", "backend": "default.qubit"},
    }
    for name, value in (("manifest.json", manifest), ("summary.json", report)):
        with (folder / name).open("x", encoding="utf-8") as file:
            json.dump(value, file, sort_keys=True, indent=2, allow_nan=False)
            file.write("\n")
    error = max(item["max_loss_gradient_error"] for item in report["checks"])
    print(f"Circuit checks {report['status']}, max loss-gradient error {error:.3g}, "
          f"median two-example time {report['benchmark']['median_seconds']:.6f}s -> {folder}")
    if report["status"] != "passed":
        raise ValueError(f"circuit checks failed; evidence saved at {folder}")
    return folder

