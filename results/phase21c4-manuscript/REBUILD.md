# Rebuild Phase 21C4

The reproducible ZIP uses repository-relative paths. It includes
scripts/build_phase21c4.py, scripts/phase21c4_architecture.py, every path in the manifest's inputs (including the
archived CSV, JSON and figure/bibliography assets), the compiled manuscript,
and pyproject.toml, uv.lock, .python-version and README.md. The generator uses
Python's standard library, NumPy and Matplotlib. Tectonic 0.17.0 and its public
IEEEtran/TeX bundle are separate prerequisites.

Extract the ZIP into a new directory. From that directory install Python 3.12
and uv, then run the commands below. Verify the original files first. The
generator refuses to overwrite its output, so rename only the extracted
manuscript folder before rebuilding. Keep the original ZIP as the archive.

```powershell
uv sync --locked --no-install-project
$py = '.\.venv\Scripts\python.exe'
& $py -m scripts.build_phase21c4 verify
Rename-Item -LiteralPath results/phase21c4-manuscript -NewName phase21c4-original
& $py -m scripts.build_phase21c4 build
tectonic --untrusted --keep-logs --keep-intermediates results/phase21c4-manuscript/paper.tex
& $py -m scripts.build_phase21c4 finalize
& $py -m scripts.build_phase21c4 verify
```

For a full repository checkout, install the project in editable mode with `uv sync --locked` (or `uv pip install --no-deps -e .` after installing locked dependencies). The manuscript ZIP omits the package source and tests; it rebuilds the manuscript only. Full experiment reproduction requires the complete repository, its documented datasets and configurations, and separate authorization for any locked evaluation.

Compilation may need network access for the public TeX bundle. Use
--only-cached when it is already available. PDF, log and figure metadata bytes
may vary with the environment. Compare source, bibliography and plotted values
when checking a rebuilt copy. Packaging requires the destination ZIP to be
absent; the package command writes results/archives/foqfl-phase21c4-reproducible.zip.
No training or holdout scoring is run.
