# FOQFL handoff

Project C:\CITY\Research\FOQFL on Windows x64. Completed phases 00–19. Phase 19 is DONE. The new fixed-state WDBC budget sweep is under results/phase19-sweep/ and the revised manuscript is results/phase19-manuscript/preview.pdf. Phase 17 is the final phase in the read-only kit. Phase 14 used the synthetic CTG fallback.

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
