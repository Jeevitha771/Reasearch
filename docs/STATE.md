# FOQFL handoff

Project C:\CITY\Research\FOQFL on Windows x64. Completed phases 00–19, **20A1–20A4**, **20B–20E**, **21A**, and **21B1 (Certification Cost Audit)**. Phase 21B1 is DONE; see docs/phases/21B1.md and results/phase21b1-cert-cost-audit/. Latest manuscript preview remains results/phase19-manuscript/preview.pdf (unmodified). Phase 17 is the final phase in the read-only kit. Phase 14 used the synthetic CTG fallback.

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
