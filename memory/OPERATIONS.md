# Operations and verification

Run commands from the repository root. On Windows use .venv/Scripts/python.exe. Install the locked environment with uv sync --locked using Python 3.12. The prior workspace used CPython 3.12.16. The lockfile and pyproject.toml record dependencies. Build LaTeX previews with Tectonic and the cached or available IEEEtran bundle.

## Read-only checks

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m scripts.phase19_sweep verify
& $py -m scripts.build_phase19 verify
& $py -m pytest -q tests/test_phase19_analysis.py tests/test_config.py tests/test_gradients.py tests/test_federated.py tests/test_fixed_states.py tests/test_results_audit.py tests/test_manuscript.py
```

The last recorded targeted run passed 49 tests. Full-suite checks may take longer. Avoid commands that rescore the frozen test set. Inspect the phase records before running any experiment.

## Preview rebuild

```powershell
$env:MPLCONFIGDIR = "$PWD\.tools\mpl"
$env:TECTONIC_CACHE_DIR = "$PWD\.tools\tectonic-cache"
& $py -m scripts.build_phase19 build --output results/phase19-manuscript-rebuild
tectonic --only-cached --untrusted --keep-logs --keep-intermediates results/phase19-manuscript-rebuild/preview.tex
```

Use a fresh output path. A new machine may need Tectonic and its public bundle installed before an offline build can succeed. Local caches and the virtual environment are not portable research evidence. The existing PDFs remain available in results/.

## Recovery

Phase 19's first publication attempt failed because Windows rejected hard-link publication. The unretained attempt is documented separately. The writer was repaired to use an exclusive lock and atomic replacement. The sweep run command reuses completed verified chunks with a matching manifest. Prefer verify for routine checks. Any deliberate new experiment needs a distinct output path and explicit protocol.
