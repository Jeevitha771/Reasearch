# FOQFL handoff

## Current deliverable · Phase 21C5

The final corrected manuscript is `results/phase21c5-manuscript/paper.pdf`
and its rebuild package is
`results/archives/foqfl-phase21c5-reproducible.zip`. See
`docs/phases/21C5.md` for the verified review decisions and checks.
The nine-page PDF was reviewed, the manifest and ZIP verified, and a clean
source rebuild succeeded. All 280 tests passed with the synthetic WDBC
guard. Earlier versions remain preserved. Author metadata is pending.

## Current deliverable · Phase 21C4

The corrected manuscript is `results/phase21c4-manuscript/paper.pdf` and
the reproducibility package is
`results/archives/foqfl-phase21c4-reproducible.zip`. See
`docs/phases/21C4.md` for the finding-by-finding audit, source checks,
verification commands, and remaining limitations.

The nine-page PDF and the package were compiled and verified against the
manifest. Earlier versions and experimental results remain preserved. The
test suite and setup checks passed with a synthetic WDBC-shaped test loader
to keep locked records inaccessible. No training, new research sampling, or
locked-holdout scoring was performed. Author and venue metadata remain open.
No commit or push was made.

Phase 21C3 is complete. The current manuscript is
results/phase21c3-manuscript/paper.pdf (9 pages, 348,877 bytes, 30/30 verified
and cited references, clickable hyperref links) and the canonical reproducible
package is results/archives/foqfl-phase21c3-reproducible.zip (1,230,653 bytes).
See docs/phases/21C3.md for the 7 verified BibTeX updates, WDBC single-center
framing fix, scoped novelty claims, Table III CSV check (exact match),
manifest/ZIP verification and test results. Phase 19, 21B2, 21C, 21C1 and 21C2
previews remain preserved untouched.

No new training, sampling or locked-holdout access was performed for the
manuscript repairs. Keep the WDBC holdout locked. The remaining submission
issues are author/venue metadata, unresolved DAQFL full-text details and the
scientific limitations documented in Phase 21C1. Await explicit instructions.

## Previous handoff


Project C:\CITY\Research\FOQFL on Windows x64. Completed phases 00–19, **20A1–20A4**, **20B–20E**, **21A**, **21B1**, **21B2**, and **21C (Final Manuscript Corrections)**. Latest revised IEEE manuscript is `results/phase21c-manuscript/paper.pdf` (**7 pages**, `324,550` bytes, Tectonic `0.17.0` offline `--only-cached` build, 0 overfull boxes, 0 undefined citations/refs, all 7 pages visually inspected). Fixed reference author metadata (`coyle2026quiver`, `nguyen2025qflsurvey`, `wdbc1995`), replaced internal phase/code labels with publication prose, shortened abstract, added Table I related-work comparison, and enlarged figure labels (`0` new shots, `0` training, `0` test calls). See docs/phases/21C.md. Prior previews `results/phase21b2-manuscript/paper.pdf` (`313,284` bytes) and `results/phase19-manuscript/preview.pdf` (`507,050` bytes) remain unmodified. Phase 17 is the final phase in the read-only kit. Phase 14 used the synthetic CTG fallback.

Phase 21B1 quantified the cost of certification offline (`0` new shots, `0` test calls): at `m=8` pilot shots (`delta_cell=0.05/48`), **100% of cells (`300/300` blocks)** hit `var_hi=1.0` (mean variance CI width `0.925`). Decomposing conditional MSE gaps shows a clean crossover: **measurement overhead dominates at 1k–2k** (`98.7%–92.6%` vs. `static_weighted`; `78.5%–46.8%` vs. `practical_reg_trace`), while **allocation/guard conservatism dominates at 10k–20k** (`70.1%–84.3%` vs. `static_weighted`; `93.8%–97.1%` vs. `practical_reg_trace`, with plug-in vs. Laplace residual confounding noted). Verified primary arXiv metadata for `arXiv:2508.15998` and `arXiv:2606.09734`. Awaiting explicit instruction for next phase.

Use PowerShell and C:\CITY\Research\FOQFL\.venv\Scripts\python.exe (CPython 3.12.16). Preserve uv.lock, prior results and the read-only kit. Keep the frozen WDBC holdout locked against retuning.

## Verified commands

```powershell
.\.venv\Scripts\python.exe -m scripts.phase19_sweep verify
.\.venv\Scripts\python.exe -m scripts.build_phase19 verify
.\.venv\Scripts\python.exe -m pytest -q tests/test_phase19_analysis.py tests/test_config.py tests/test_gradients.py tests/test_federated.py tests/test_fixed_states.py tests/test_results_audit.py tests/test_manuscript.py
```

All 49 targeted tests passed. The independent sweep audit verified 7,500 measured rounds, 57,000,000 shots, 960,000 discarded shots within that total, 1,530 exact diagnostic settings and zero test-scoring calls. See docs/phases/19.md for the protocol, preflight accounting and rebuild commands.

## Interfaces and evidence

- scripts/phase19_sweep.py resumes or audits the compressed round records. scripts/build_phase19.py builds the preview, vector figures, numerical method table and paired contrast table from verified data.
- Guarded had lower MSE than matched uniform at all five budgets. Against practical uniform, the pointwise intervals favored practical uniform at 1,000 shots and Guarded at 5,000, 10,000 and 20,000. The 2,000-shot interval spans zero. Guarded used 512 more overhead shots and took about 3.2–3.4 times as long in the simulator.
- results/phase18-final/preview.pdf and earlier previews remain preserved. The original holdout remains locked under results/evaluation/0cb581a12fb5e83c8e76890d/. Its guarded-minus-practical AP contrast was −0.10 percentage points with paired bootstrap interval [−0.34, +0.12]. docs/sources.csv retains the unresolved DAQFL equation and algorithm items.

The sweep evaluates fixed training states on one split. Its seed-block intervals do not assess retraining, accuracy at other budgets or hardware timing.
