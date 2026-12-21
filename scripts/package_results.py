"""Package verified phase 16 aggregates and reconstruction code in a local ZIP."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

if __package__:
    from .package_pilot import CREDENTIAL, MODULES, create
    from .reconstruct_results import PANEL, reconstruct
else:
    from package_pilot import CREDENTIAL, MODULES, create
    from reconstruct_results import PANEL, reconstruct


ROOT = Path(__file__).resolve().parents[1]
INDEX = "ARCHIVE-MANIFEST.json"
ANALYSIS_ITEMS = ("manifest.json", "summary.json", "heldout-seeds.csv", "common-state-seeds.csv",
                  "paired-intervals.csv", "heldout-ap.png", "common-states.png")
EXTRA_MODULES = ("accuracy_controls", "adaptive", "controls", "ctg", "ctg_circuit", "ctg_data", "evaluation",
                 "evaluation_protocol", "gamma", "gamma_audit", "stress", "stress_noise", "stress_round")


def payload(analysis):
    panel = ROOT / PANEL
    protocol = json.loads((panel / "protocol.json").read_text(encoding="utf-8"))
    seeds = protocol["plan"]["shards"]["primary"]["seeds"]
    release = analysis.resolve().relative_to(ROOT).as_posix()
    fixed = "results/fixed-states/989acf6a500a96a47177b3d3"
    pilot = "results/pilot-report/107fcea5b4c4f8dd"
    names = [
        ".python-version", "pyproject.toml", "uv.lock", "README.md", "configs/pilot.yaml", "docs/RESULTS.md",
        "scripts/analyze_results.py", "scripts/audit_result_sources.py", "scripts/build_pilot_report.py",
        "scripts/check_evaluation.py", "scripts/package_pilot.py", "scripts/package_results.py",
        "scripts/reconstruct_results.py", "scripts/report_training_pilot.py",
        *(f"src/foqfl/{module}.py" for module in [*MODULES, *EXTRA_MODULES]),
        *(f"{PANEL}/{name}" for name in ("protocol.json", "preflight.json", "primary/run-manifest.json",
                                         "primary/training-seal.json", "primary/summary.json", "primary/completion-lock.json")),
        *(f"{PANEL}/primary/test-results/seed-{seed}.json" for seed in seeds),
        *(f"{fixed}/{name}" for name in ("manifest.json", "summary.json", "decisions.jsonl")),
        *(f"{pilot}/{name}" for name in ("manifest.json", "summary.json")),
        *(f"{release}/{name}" for name in ANALYSIS_ITEMS),
    ]
    files = {}
    for name in sorted(names):
        path = ROOT / name
        if path.resolve(strict=True) != path or not path.is_file() or path.is_symlink():
            raise ValueError(f"unexpected linked or non-file input {name}")
        data = path.read_bytes()
        if not name.endswith(".png") and CREDENTIAL.search(data):
            raise ValueError(f"possible credential found in {name}")
        files[name] = data
    manifest = json.loads(files[f"{release}/manifest.json"])
    for name, checksum in manifest["artifacts"].items():
        if sha256(files[f"{release}/{name}"]).hexdigest() != checksum:
            raise ValueError(f"analysis artifact changed {name}")
    reconstructed = reconstruct(files.__getitem__)
    files["REPRODUCE.md"] = (
        "# Reconstruct the frozen primary contrast\n\n"
        "From the extracted archive root run `python scripts/reconstruct_results.py`. "
        "Python's standard library is sufficient. The script checks the locked aggregate hashes and "
        "recomputes the mean of the ten paired AP differences. The expected mean is about -0.000964 "
        "on the unit AP scale. From the workspace the same command accepts the local ZIP via `--archive`.\n\n"
        "Full ledger and split verification uses the original workspace's training checkpoints and split receipts. "
        "The ZIP contains aggregate test metrics, common-state diagnostics and hashes for the full records. "
        "See `docs/RESULTS.md` for the generated tables and figures.\n"
    ).encode("utf-8")
    files[INDEX] = (json.dumps({
        "files": {name: sha256(data).hexdigest() for name, data in files.items()},
        "reconstruction": reconstructed,
        "scope": "local aggregate evidence, no datasets, row-level predictions, full training ledgers or setup kit",
    }, sort_keys=True, indent=2) + "\n").encode("utf-8")
    return dict(sorted(files.items()))


def verify(archive, files):
    with ZipFile(archive) as source:
        if source.namelist() != list(files) or source.testzip() is not None:
            raise ValueError("archive members or CRC differ")
        if any(source.read(name) != data for name, data in files.items()):
            raise ValueError("archive member bytes differ from the allowlist")
        info = json.loads(source.read(INDEX))
        if reconstruct(source.read) != info["reconstruction"]:
            raise ValueError("archive did not reproduce the frozen primary result")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--verify", action="store_true", help="verify an existing ZIP only")
    args = parser.parse_args()
    files = payload(args.analysis)
    if not args.verify:
        create(args.archive, files)
    verify(args.archive, files)
    print(f"Verified {len(files)} files and paired AP reconstruction in {args.archive.resolve()}")
    print(f"SHA-256 {sha256(args.archive.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
