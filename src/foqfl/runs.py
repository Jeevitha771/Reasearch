"""Content-addressed reservations. No run is started by reserving a folder."""

from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

from .config import Method, RunConfig, validate_seed


def code_version() -> str:
    """Identify installed source even in workspaces without Git."""
    root = Path(__file__).parent
    digest = sha256()
    for path in sorted(root.rglob("*.py"), key=lambda p: p.relative_to(root).as_posix()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_text(encoding="utf-8").encode() + b"\0")
    return f"{version('foqfl')}+{digest.hexdigest()}"


def reserve_folder(root: Path, identity: dict) -> Path:
    """Reserve a new content-addressed folder for a run or data preparation."""
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    # Keep space for output names under long Windows temporary paths.
    folder = Path(root) / sha256(canonical.encode()).hexdigest()[:24]
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def reserve_run(root: Path, config: RunConfig, method: Method, seed: int) -> Path:
    """Create a new run exclusively. Never reopen or replace an existing run."""
    method = Method(method)
    validate_seed(seed)
    if seed not in config.seeds:
        raise ValueError("seed must appear in the config")
    identity = {
        "method": method.value,
        "config": asdict(config),
        "seed": seed,
        "code_version": code_version(),
    }
    folder = reserve_folder(root, identity)
    manifest = {
        **identity,
        "run_id": folder.name,
        "python": platform.python_version(),
        "planned_per_round": asdict(config.budget(method)),
        "status": "reserved",
    }
    with (folder / "manifest.json").open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, sort_keys=True)
        file.write("\n")
    return folder
