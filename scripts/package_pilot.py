"""Create or verify the local phase 09 ZIP using a closed file list."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
REPORT = "results/pilot-report/107fcea5b4c4f8dd"
# Pin the reviewed aggregate release. Never follow filenames supplied by a result file.
MANIFEST_HASH = "6125a9df428dd1678e545ee969560bc597a4ca2f0a335c0d53bc6e81e8e948f7"
MODULES = """__init__ __main__ config data data_artifacts federated fixed_states gradients intervals
partitions pilot_audit protection protection_checks quantum quantum_checks randomness round_artifacts
runs sampling sampling_checks scheduler scheduler_checks training""".split()
TESTS = """config data federated fixed_states gradients intervals protection quantum reproducibility
sampling scheduler training pilot_report""".split()
SCRIPTS = "build_pilot_report check_setup falsify_fixed_states package_pilot report_training_pilot".split()
ARTIFACTS = ("paired-mse.png", "variance-conflict.png", "summary.json")
FILES = sorted([
    ".python-version", "pyproject.toml", "uv.lock", "README.md", "docs/PILOT.md",
    "configs/pilot.yaml", "configs/smoke.yaml",
    *(f"src/foqfl/{module}.py" for module in MODULES),
    *(f"tests/test_{name}.py" for name in TESTS),
    *(f"scripts/{name}.py" for name in SCRIPTS),
    *(f"{REPORT}/{name}" for name in ("manifest.json", *ARTIFACTS)),
])
CREDENTIAL = re.compile(
    rb"-----BEGIN [A-Z ]*PRIVATE KEY-----|https?://[^/\s]+:[^/\s]+@|"
    rb"(?:gh[pousr]_|github_pat_|sk-)[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16}|"
    rb"(?i:(?:password|api[_-]?key|access[_-]?token|secret)\s*[:=]\s*['\"]?[^\s'\"]{6,})"
)


def payload(root=ROOT):
    files = {}
    for name in FILES:
        path = root / name
        if path.resolve(strict=True) != path or not path.is_file() or path.is_symlink():
            raise ValueError(f"unexpected linked or non-file input {name}")
        data = path.read_bytes()
        if not name.endswith(".png") and CREDENTIAL.search(data):
            raise ValueError(f"possible credential in {name}")
        files[name] = data
    manifest = files[f"{REPORT}/manifest.json"]
    if sha256(manifest).hexdigest() != MANIFEST_HASH:
        raise ValueError("unexpected release manifest")
    metadata = json.loads(manifest)
    for name, expected in metadata["inputs"].items():
        if sha256(files[name]).hexdigest() != expected:
            raise ValueError(f"input changed {name}")
    for name in ARTIFACTS:
        if sha256(files[f"{REPORT}/{name}"]).hexdigest() != metadata["outputs"][name]:
            raise ValueError(f"release artifact changed {name}")
    return files


def create(path, files):
    path.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(path, "x") as archive:
        for name, data in files.items():
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)


def verify(path, files):
    with ZipFile(path) as archive:
        if archive.namelist() != FILES or archive.testzip() is not None:
            raise ValueError("wrong members or CRC failure")
        for name in FILES:
            if archive.read(name) != files[name]:
                raise ValueError(f"archive content mismatch {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--verify", action="store_true", help="verify an existing ZIP only")
    args = parser.parse_args()
    files = payload()
    if not args.verify:
        create(args.archive, files)
    verify(args.archive, files)
    print(f"Verified {len(files)} files in {args.archive.resolve()}")
    print(f"SHA-256 {sha256(args.archive.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
