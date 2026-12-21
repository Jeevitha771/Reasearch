"""Analytic, synthetic-angle check of the final CNOT and its local channels.

No data files, training, or finite-shot measurements are used.
"""
import json
from pathlib import Path

import numpy as np
import pennylane as qml

from foqfl.quantum import RING, ansatz


def run():
    device = qml.device("default.mixed", wires=4)

    def circuit(x, theta, p, mode, wire):
        if mode == "original":
            ansatz(x, theta, depolarizing=p)
        else:
            for w in range(4):
                qml.RY(x[w], wires=w)
                if p:
                    qml.DepolarizingChannel(p, wires=w)
            for layer in range(2):
                for w in range(4):
                    qml.RY(theta[4 * layer + w], wires=w)
                    if p:
                        qml.DepolarizingChannel(p, wires=w)
                for edge in RING:
                    final = layer == 1 and edge == RING[-1]
                    if not final:
                        qml.CNOT(wires=edge)
                    if p and (not final or mode == "omit_gate_only"):
                        for w in edge:
                            qml.DepolarizingChannel(p, wires=w)
        return qml.expval(qml.PauliZ(wire))

    evaluate = qml.QNode(circuit, device, interface=None, diff_method=None)
    rng = np.random.default_rng(214)
    rows = []
    for p in (0.0, 0.005, 0.02):
        for wire in range(4):
            gate_only, gate_and_noise = [], []
            for _ in range(12):
                x, theta = rng.uniform(-np.pi, np.pi, 4), rng.uniform(-0.5, 0.5, 8)
                original = float(evaluate(x, theta, p, "original", wire))
                gate_only.append(abs(original - float(evaluate(x, theta, p, "omit_gate_only", wire))))
                gate_and_noise.append(abs(original - float(evaluate(x, theta, p, "omit_gate_and_noise", wire))))
            rows.append({"depolarizing": p, "readout_wire": wire,
                         "max_gate_only_difference": max(gate_only),
                         "max_gate_and_noise_difference": max(gate_and_noise)})
    return {"angles": "12 synthetic draws per probability and wire; seed 214",
            "shots": 0, "rows": rows}


if __name__ == "__main__":
    output = Path("docs/phases/21C4-circuit-audit.json")
    output.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf-8")
