"""Verify the installed package from any shell, without reserving real runs."""

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def check(*args: str, capture: bool = False) -> str | None:
    print("+ python -m", *args, flush=True)
    return subprocess.run(
        [sys.executable, "-m", *args], cwd=ROOT, text=True, check=True,
        stdout=subprocess.PIPE if capture else None,
    ).stdout


if __name__ == "__main__":
    check("foqfl", "--help")
    check("foqfl", "doctor")
    for name in ("pilot", "smoke"):
        output = check("foqfl", "validate-config", "--config", f"configs/{name}.yaml", capture=True)
        plan = json.loads(output)["planned_per_round"]
        print("Production per round", {key: row["production"] for key, row in plan.items()}, flush=True)
    check("pytest", "-q")
