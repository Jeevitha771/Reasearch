"""Phase 20A4 consolidated paired baseline evaluation (0 new sampled shots).

Reuses verified artifacts from Phase 19, Phase 20A2, and Phase 20A3 only.
Does not access the locked test set or modify any prior results/manuscripts.
"""

from __future__ import annotations

import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from foqfl.config import BaselineMethod, Method

from .build_manuscript import check, digest, encoded, file_bytes, read
from .phase19_analysis import BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, interval, rates
from .phase19_sweep import BUDGETS, GUARD, MATCHED, PRACTICAL, REPEATS

P19_DIR = Path("results/phase19-sweep")
P20A1_DIR = Path("results/phase20a1-trace-diagnosis")
P20A2_DIR = Path("results/phase20a2-static-weighted")
P20A3_DIR = Path("results/phase20a3-regularized-trace")
OUTPUT = Path("results/phase20a4-paired-eval")

STATIC = BaselineMethod.STATIC_WEIGHTED.value
REG_PRAC = BaselineMethod.PRACTICAL_REGULARIZED_TRACE.value
REG_REF = BaselineMethod.REGULARIZED_TRACE_REFERENCE.value

PRIMARY_METHODS = (
    GUARD.value,
    STATIC,
    REG_PRAC,
    REG_REF,
    PRACTICAL.value,
)
METRICS = ("mse", "conditional_mse", "directional_variance", "runtime_ms")
FORMAL_GUARD_STATUS = {
    GUARD.value: "formal_conditional_certificate",
    STATIC: "none_nonadaptive_unweighted_to_guard",
    REG_PRAC: "none_empirical_only",
    REG_REF: "none_empirical_only",
    PRACTICAL.value: "none_reclaimed_budget_uniform",
}


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_phase20a4(output: Path = OUTPUT) -> dict:
    p19_manifest = read(P19_DIR / "manifest.json")
    p19_verified = read(P19_DIR / "verified.json")
    p20a2_manifest = read(P20A2_DIR / "manifest.json")
    p20a3_manifest = read(P20A3_DIR / "manifest.json")
    p20a1_summary = read(P20A1_DIR / "summary.json")

    p19_rows = p19_verified["rows"]
    p20a2_rows = json.loads(gzip.decompress(file_bytes(P20A2_DIR / "records.json.gz")))
    p20a3_rows = json.loads(gzip.decompress(file_bytes(P20A3_DIR / "records.json.gz")))

    # Verify cross-phase provenance hashes match Phase 19 exactly.
    p19_manifest_sha = digest(file_bytes(P19_DIR / "manifest.json"))
    p19_verified_sha = digest(file_bytes(P19_DIR / "verified.json"))
    check(p20a2_manifest["source_phase19_manifest_sha256"] == p19_manifest_sha,
          "20A2 Phase 19 manifest hash mismatch")
    check(p20a2_manifest["source_phase19_verified_sha256"] == p19_verified_sha,
          "20A2 Phase 19 verified hash mismatch")
    check(p20a3_manifest["source_phase19_manifest_sha256"] == p19_manifest_sha,
          "20A3 Phase 19 manifest hash mismatch")
    check(p20a3_manifest["source_phase19_verified_sha256"] == p19_verified_sha,
          "20A3 Phase 19 verified hash mismatch")
    check(p20a1_summary["source_manifest_sha256"] == p19_manifest_sha,
          "20A1 Phase 19 manifest hash mismatch")

    seeds = list(p19_manifest["fixed_config"]["seeds"])
    states = len(p19_manifest["anchors"]) // len(seeds)
    check(len(seeds) == 10 and states == 3 and REPEATS == 10, "unexpected sweep design")

    all_rows = p19_rows + p20a2_rows + p20a3_rows
    all_methods = [m.value for m in Method] + [STATIC, REG_PRAC, REG_REF]
    index = {}
    for row in all_rows:
        key = (int(row["budget"]), int(row["seed"]), int(row["checkpoint"]), int(row["repeat"]), row["method"])
        check(key not in index, f"duplicate record {key}")
        check(sum(row["stages"].values()) == int(row["budget"]), f"stage total mismatch at {key}")
        index[key] = row

    expected_per_method = len(BUDGETS) * len(seeds) * states * REPEATS
    check(len(index) == len(all_methods) * expected_per_method, "incomplete combined dataset")

    # Verify directional increase flags use the exact same Phase 19 uniform comparators.
    for budget in BUDGETS:
        for seed in seeds:
            for ckpt in (0, 10, 29):
                for rep in range(REPEATS):
                    dv_m = index[(budget, seed, ckpt, rep, MATCHED.value)]["directional_variance"]
                    dv_p = index[(budget, seed, ckpt, rep, PRACTICAL.value)]["directional_variance"]
                    for mval in PRIMARY_METHODS:
                        row = index[(budget, seed, ckpt, rep, mval)]
                        dv = row["directional_variance"]
                        if dv_m is not None:
                            check(bool(row[f"increase_vs_{MATCHED.value}"]) == (dv - dv_m > 1e-12),
                                  f"matched increase flag mismatch at {(budget, seed, ckpt, rep, mval)}")
                        if dv_p is not None:
                            check(bool(row[f"increase_vs_{PRACTICAL.value}"]) == (dv - dv_p > 1e-12),
                                  f"practical increase flag mismatch at {(budget, seed, ckpt, rep, mval)}")

    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(seeds), size=(BOOTSTRAP_REPLICATES, len(seeds)))

    primary_csv = []
    contrasts_csv = []
    protection_csv = []
    seed_wins_csv = []
    by_budget = {}
    accounting_by_source = Counter()

    for mval in PRIMARY_METHODS:
        src = ("phase19" if mval in (GUARD.value, PRACTICAL.value)
               else "phase20a2" if mval == STATIC
               else "phase20a3")
        arm_all = [r for r in all_rows if r["method"] == mval]
        accounting_by_source[src] += sum(sum(r["stages"].values()) for r in arm_all)

    for budget in BUDGETS:
        blocks = {}
        stats = {}
        for mval in list(PRIMARY_METHODS) + [MATCHED.value]:
            arm = [index[(budget, s, c, rep, mval)]
                   for s in seeds for c in (0, 10, 29) for rep in range(REPEATS)]
            by_seed = {s: [r for r in arm if int(r["seed"]) == s] for s in seeds}
            seed_vals = {
                metric: [
                    float(np.median([r["runtime_seconds"] * 1000 for r in grp]))
                    if metric == "runtime_ms"
                    else float(np.mean([r[metric] for r in grp if r[metric] is not None]))
                    for grp in by_seed.values()
                ]
                for metric in METRICS
            }
            blocks[mval] = seed_vals
            if mval not in PRIMARY_METHODS:
                continue

            stages = {k: sum(r["stages"][k] for r in arm) for k in arm[0]["stages"]}
            total_shots = sum(stages.values())
            discarded = sum(int(r["discarded_shots"]) for r in arm)
            prod_per_round = stages["production"] / len(arm)
            overhead_per_round = budget - prod_per_round
            fb = rates(r["fallback"] for r in arm)
            inc_m = rates(r[f"increase_vs_{MATCHED.value}"] for r in arm)
            inc_p = rates(r[f"increase_vs_{PRACTICAL.value}"] for r in arm)

            cov = [r["interval_audit"] for r in arm if r.get("interval_audit") is not None
                   and r["interval_audit"]["protected_family_covered"] is not None]
            covered = [r for r in cov if r["protected_family_covered"]]
            cov_rate = rates(r["protected_family_covered"] for r in cov)
            cert_viol = rates(r["covered_guard_violation"] for r in covered)

            metric_summary = {k: interval(v, draws) for k, v in seed_vals.items()}
            stats[mval] = {
                "metrics": metric_summary,
                "rounds": len(arm),
                "total_shots": total_shots,
                "discarded_shots": discarded,
                "overhead_per_round": overhead_per_round,
                "production_per_round": prod_per_round,
                "fallback": fb,
                "increases_vs_matched_uniform": inc_m,
                "increases_vs_practical_uniform": inc_p,
                "formal_guarantee": FORMAL_GUARD_STATUS[mval],
                "covered_family": cov_rate,
                "covered_certificate_violations": cert_viol,
            }

            flat = {
                "budget": budget,
                "method": mval,
                "formal_guarantee": FORMAL_GUARD_STATUS[mval],
                "rounds": len(arm),
                "total_shots": total_shots,
                "discarded_shots": discarded,
                "overhead_per_round": overhead_per_round,
                "production_per_round": prod_per_round,
                "fallback_events": fb["events"],
                "fallback_rate": fb["rate"],
            }
            for metric in METRICS:
                for field_name, val in metric_summary[metric].items():
                    flat[f"{metric}_{field_name}"] = val
            primary_csv.append(flat)

            protection_csv.append({
                "budget": budget,
                "method": mval,
                "formal_guarantee": FORMAL_GUARD_STATUS[mval],
                "inc_vs_matched_uniform_events": inc_m["events"],
                "inc_vs_matched_uniform_eligible": inc_m["eligible"],
                "inc_vs_matched_uniform_rate": inc_m["rate"],
                "inc_vs_practical_uniform_events": inc_p["events"],
                "inc_vs_practical_uniform_eligible": inc_p["eligible"],
                "inc_vs_practical_uniform_rate": inc_p["rate"],
                "covered_family_events": cov_rate["events"],
                "covered_family_eligible": cov_rate["eligible"],
                "covered_cert_violations_events": cert_viol["events"],
                "covered_cert_violations_eligible": cert_viol["eligible"],
                "fallback_events": fb["events"],
                "fallback_eligible": fb["eligible"],
                "overhead_per_round": overhead_per_round,
                "discarded_per_round": discarded / len(arm),
            })

        # Guarded minus each comparator (plus strongest-simple comparisons).
        pairs = [
            (GUARD.value, STATIC),
            (GUARD.value, REG_PRAC),
            (GUARD.value, REG_REF),
            (GUARD.value, PRACTICAL.value),
            (GUARD.value, MATCHED.value),
            (STATIC, REG_PRAC),
            (STATIC, PRACTICAL.value),
            (REG_PRAC, PRACTICAL.value),
        ]
        paired_b = {}
        for a_name, b_name in pairs:
            key = f"{a_name}_minus_{b_name}"
            res = {
                metric: interval(np.asarray(blocks[a_name][metric]) - np.asarray(blocks[b_name][metric]), draws)
                for metric in METRICS
            }
            paired_b[key] = res
            row_c = {"budget": budget, "contrast": key}
            for metric in METRICS:
                for field_name, val in res[metric].items():
                    row_c[f"{metric}_{field_name}"] = val
            contrasts_csv.append(row_c)

            if a_name == GUARD.value:
                seed_wins_csv.append({
                    "budget": budget,
                    "baseline": b_name,
                    "guarded_mse_wins_of_10_seeds": int(np.sum(
                        np.asarray(blocks[GUARD.value]["mse"]) < np.asarray(blocks[b_name]["mse"])
                    )),
                    "guarded_cond_mse_wins_of_10_seeds": int(np.sum(
                        np.asarray(blocks[GUARD.value]["conditional_mse"]) < np.asarray(blocks[b_name]["conditional_mse"])
                    )),
                    "guarded_dir_var_wins_of_10_seeds": int(np.sum(
                        np.asarray(blocks[GUARD.value]["directional_variance"]) < np.asarray(blocks[b_name]["directional_variance"])
                    )),
                })

        by_budget[str(budget)] = {"methods": stats, "paired": paired_b}

    # Verify shot totals for the 5 primary methods across all 5 budgets.
    total_primary_shots = sum(r["total_shots"] for r in primary_csv)
    check(total_primary_shots == sum(BUDGETS) * len(seeds) * states * REPEATS * len(PRIMARY_METHODS),
          "primary shot total mismatch")
    total_all_reused_shots = sum(sum(r["stages"].values()) for r in all_rows)
    check(total_all_reused_shots == 57_000_000 + 11_400_000 + 22_800_000,
          "reused shot total mismatch across phases 19, 20A2, 20A3")

    # Best mean MSE method per budget among the 5 primary methods.
    best_by_budget = {}
    for budget in BUDGETS:
        mstats = by_budget[str(budget)]["methods"]
        best_mse = min(PRIMARY_METHODS, key=lambda m: mstats[m]["metrics"]["mse"]["mean"])
        best_cond = min(PRIMARY_METHODS, key=lambda m: mstats[m]["metrics"]["conditional_mse"]["mean"])
        best_dv = min(PRIMARY_METHODS, key=lambda m: mstats[m]["metrics"]["directional_variance"]["mean"])
        best_by_budget[str(budget)] = {
            "best_mse_method": best_mse,
            "best_mse": mstats[best_mse]["metrics"]["mse"]["mean"],
            "best_conditional_mse_method": best_cond,
            "best_conditional_mse": mstats[best_cond]["metrics"]["conditional_mse"]["mean"],
            "best_directional_variance_method": best_dv,
            "best_directional_variance": mstats[best_dv]["metrics"]["directional_variance"]["mean"],
        }

    output.mkdir(parents=True, exist_ok=True)
    run_manifest = {
        "phase": "20A4",
        "title": "Consolidated paired baseline evaluation (zero new sampled shots)",
        "primary_methods": list(PRIMARY_METHODS),
        "budgets": list(BUDGETS),
        "seeds": seeds,
        "states_per_seed": states,
        "repeats": REPEATS,
        "new_sampled_shots": 0,
        "reused_primary_rounds": len(PRIMARY_METHODS) * expected_per_method,
        "reused_primary_shots": total_primary_shots,
        "reused_all_8_methods_rounds": len(all_rows),
        "reused_all_8_methods_shots": total_all_reused_shots,
        "source_shots_primary": dict(accounting_by_source),
        "source_hashes": {
            "phase19_manifest": p19_manifest_sha,
            "phase19_verified": p19_verified_sha,
            "phase20a2_manifest": digest(file_bytes(P20A2_DIR / "manifest.json")),
            "phase20a3_manifest": digest(file_bytes(P20A3_DIR / "manifest.json")),
        },
        "test_scoring_calls": 0,
        "multiplicity_note": (
            "All 95% intervals are pointwise descriptive whole-seed paired bootstrap intervals "
            "(20,000 replicates, seed=19019), not simultaneous across budgets or contrasts."
        ),
        "runtime_note": (
            "Runtimes for static_weighted (20A2) and regularized trace (20A3) were collected "
            "in separate execution sessions from Phase 19."
        ),
    }
    (output / "manifest.json").write_bytes(encoded(run_manifest))
    _write_csv(output / "primary-methods.csv", primary_csv)
    _write_csv(output / "paired-contrasts.csv", contrasts_csv)
    _write_csv(output / "protection-and-guarantees.csv", protection_csv)
    _write_csv(output / "seed-wins.csv", seed_wins_csv)
    summary = {
        "manifest": run_manifest,
        "best_by_budget": best_by_budget,
        "by_budget": by_budget,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "new_sampled_shots": 0,
        "reused_primary_rounds": run_manifest["reused_primary_rounds"],
        "reused_primary_shots": run_manifest["reused_primary_shots"],
        "reused_all_8_methods_shots": total_all_reused_shots,
        "best_by_budget": best_by_budget,
        "output": output.as_posix(),
    }, indent=2))
    return summary


if __name__ == "__main__":
    run_phase20a4()
