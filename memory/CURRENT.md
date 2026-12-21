# Current FOQFL handover

## Status

Completed through Phase 21C1. Read docs/STATE.md and the corresponding
docs/phases/ records for the authoritative history. This directory contains
snapshots of the phase reports, including the Phase 20 experiments and the
Phase 21 manuscript work. Earlier notes and follow-up prompts describe the
protocol as originally proposed.

## Current deliverables

- Final PDF: results/phase21c1-manuscript/paper.pdf
- Canonical ZIP: results/archives/foqfl-phase21c1-reproducible.zip
- Generator: scripts/build_phase21c1.py
- Manifest and rebuild guide: results/phase21c1-manuscript/manifest.json and REBUILD.md
- Audit and hashes: docs/phases/21C1.md
- Earlier manuscript versions and ZIPs remain preserved. The standalone
  results/phase21c1-manuscript.zip lacked the generator and inputs and is currently absent.

## Verification

Run from the repository root with the locked Python environment.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m scripts.build_phase21c1 verify
& $py -m scripts.build_phase21c1 verify-package
& $py -m pytest -q tests/test_phase21c1.py
```

The clean temporary rebuild from the canonical ZIP passed using Tectonic
0.17.0 with the cached public bundle. The TeX, bibliography and checked plot
files matched. PDF and log bytes can differ across builds. See REBUILD.md
for the extracted-package workflow.

## Research scope and limitations

The Phase 20 reports cover stronger static and regularized trace baselines,
paired training and robustness studies, and a DAQFL-inspired proxy. Phase 21A
and 21B1 record novelty, statistical and certification-cost audits. Phases
21B2, 21C and 21C1 produced the separately versioned manuscript and repairs.
Guarded protects a frozen estimated direction against a matched uniform
reference under conditional assumptions. The regularized-trace comparison
also changes the estimator, so it cannot isolate the guard-only effect.
The study is retrospective WDBC CPU simulation. DAQFL exact implementation
details remain unverified. Author and venue metadata remain open.

## Continuation

Preserve all prior results and manuscript versions. Do not rescore or use
the locked holdout for method selection. Do not launch training or a new phase
without an explicit request. Use the phase reports for commands, evidence,
limitations and accounting. The old ARTIFACTS.md inventory describes the
Phase 19 handover snapshot.
