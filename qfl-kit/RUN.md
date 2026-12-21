# Instructions for one Codex session

The workspace root is the parent of qfl-kit/. Keep this kit read-only. Implement in the workspace, outside the kit. Follow applicable repository instructions and preserve existing code, files and user changes. No publishing, remote pushes, paid services, real patient data or hardware runs. These are simulated hospitals.

## Start small

1. Read docs/STATE.md if present (required after 00), qfl-kit/SPEC.md and exactly the requested qfl-kit/phases/NN.md. Read only the notes it names, applicable repository instructions and the specific source/test sections needed. Use symbol searches before opening large files. Do not read START.html, other phases, an entire paper, chat histories, datasets, full logs or previous experiment dumps into the context.
2. Check prerequisites and actual files. If a prerequisite is broken, attempt a small local repair and retest. If substantial prior work is missing, identify the exact phase to resume, keep results intact and record BLOCKED. Never start from scratch over an existing project.
3. Complete the one phase, including its tests and documentation. Keep the existing package and CLI consistent. Prefer runnable code to plans. Resolve routine implementation details locally. Use isolated dependencies and the recorded interpreter. Do not change test criteria to make a result pass. Record design changes and why.
4. Use local scripts for sweeps and statistics. Redirect verbose output to logs. Inspect compact summaries, one relevant traceback at a time and up to about 40 lines per excerpt. If context gets tight, checkpoint runnable work and an exact resume command before continuing in a fresh chat. Never print datasets, raw per-example gradients, credentials or full diffs.

## Finish every phase

- Run the phase checks plus relevant regressions. Verify outputs by reading summaries. Save a short docs/phases/NN.md with commands, status, measured evidence, changed paths and known limitations. Use a separate results folder per configuration. Avoid overwriting previous experiments.
- Rewrite docs/STATE.md as a rolling handoff, at most 350 words. Include project path, interpreter, completed phase IDs, current phase and status, interface/file map, key decisions, last passing command, output paths, unresolved issue and exact next phase or resume command. Archive detail in the individual phase note. Never append the whole conversation. No edits to the prompt kit.
- Mark DONE only when this phase's required checks pass. An unfavorable research result is a valid outcome. Use PARTIAL or BLOCKED for incomplete checks. Preserve failed run details, fix real bugs, rerun only affected work and record any unavoidable limitation. No fabricated results, guessed citations or claims of novelty, clinical benefit or quantum advantage.
- Reply in plain English in at most 180 words. Give the status, one useful finding, tests and artifacts, a limitation, and the exact next one-line Codex prompt. Stop after this phase. Keep optional extensions opt-in. For a partial run, name this same phase in the resume prompt.
