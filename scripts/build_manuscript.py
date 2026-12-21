"""Build and verify the local phase-17 manuscript from frozen artifacts."""

import argparse
import ast
import csv
from datetime import date
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

if __package__:
    from .reconstruct_results import PANEL, reconstruct
else:
    from reconstruct_results import PANEL, reconstruct


ANALYSIS = Path("results/analysis/e334ba396a71751f6f41525e")
FIXED = Path("results/fixed-states/989acf6a500a96a47177b3d3")
PILOT = Path("results/pilot-report/107fcea5b4c4f8dd/summary.json")
LEDGER = Path("docs/sources.csv")
PAPER = Path("manuscript/paper.tex")
CORE = ("guarded_box", "uniform_reference", "practical_uniform")
NAMES = {"guarded_box": "Guarded", "uniform_reference": "Matched uniform", "trace_reference": "Matched trace",
         "practical_trace": "Practical trace", "practical_uniform": "Practical uniform"}
FIGURES = ("heldout-ap.png", "common-states.png")


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def file_bytes(path):
    return Path(path).read_bytes()


def digest(data):
    return sha256(data).hexdigest()


def read(path):
    return json.loads(file_bytes(path))


def encoded(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def bibliography(text):
    with LEDGER.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    by_key = {}
    for row in rows:
        key = row["key"]
        date.fromisoformat(row["searched_utc"])
        check(re.fullmatch(r"[a-z][a-z0-9_]+", key) and key not in by_key and row["include"] in ("", "yes")
              and row["status"] in ("verified", "metadata_only", "unresolved")
              and all(row[k] for k in ("title", "claim", "locator", "access")), f"invalid source register row {key}")
        by_key[key] = row
    cited = {key.strip() for group in re.findall(r"\\cite\{([^}]+)\}", text) for key in group.split(",")}
    check(cited == {k for k, v in by_key.items() if v["include"] == "yes"}, "source register and citation keys differ")
    entries, identifiers = [], set()
    for key in sorted(cited):
        row = by_key[key]
        venues = {"article": "journal", "inproceedings": "booktitle", "misc": "howpublished"}
        kind, identifier = row["bib_type"], row["identifier"]
        check(kind in venues and row["status"] != "unresolved" and re.fullmatch(r"\d{4}", row["year"])
              and identifier and identifier not in identifiers and row["source_url"].startswith("https://")
              and row["authors"] and row["venue"], f"missing or duplicate bibliography metadata for {key}")
        identifiers.add(identifier)
        fields = {"author": row["authors"], "title": "{" + row["title"] + "}", "year": row["year"],
                  venues[kind]: row["venue"], **{k: row[k] for k in ("volume", "number", "pages") if row[k]},
                  "url": row["source_url"]}
        if identifier.startswith("10."):
            fields["doi"] = identifier
        elif identifier.startswith("arXiv:"):
            fields["note"] = identifier
        entries.append("\n".join([f"@{kind}{{{key},", *(f"  {k} = {{{v}}}," for k, v in fields.items()), "}"]))
    return ("\n\n".join(entries) + "\n").encode(), {
        "entries": len(entries), "cited_keys": sorted(cited),
        "unresolved": sorted(row["key"] for row in rows if row["status"] != "verified"),
    }


def sources():
    analysis_path = ANALYSIS / "manifest.json"
    meta = read(analysis_path)
    check(meta["analysis_id"] == ANALYSIS.name and meta["panel_id"] == Path(PANEL).name,
          "analysis does not match the panel")
    check(all(digest(file_bytes(ANALYSIS / name)) == expected for name, expected in meta["artifacts"].items()),
          "analysis artifact hash mismatch")
    protocol, lock = Path(PANEL) / "protocol.json", Path(PANEL) / "primary/completion-lock.json"
    check(digest(file_bytes(lock)) == meta["completion_lock_sha256"], "completion lock hash mismatch")
    reconstructed = reconstruct(file_bytes, PANEL)
    check(all(digest(file_bytes(FIXED / name)) == expected
              for name, expected in meta["common_state_hashes"].items()), "shared-state source hash mismatch")
    report = read(ANALYSIS / "summary.json")
    primary = report["paired"]["test"]["practical_uniform"]["average_precision"]
    check(report["status"] == "passed" and isclose(primary["mean"], reconstructed["mean_difference"], abs_tol=1e-14)
          and primary["seed_differences"] == reconstructed["by_seed"]
          and report["locked"]["summary"] == read(Path(PANEL) / "primary/summary.json"),
          "analysis differs from the independently reconstructed locked contrast")
    plan = read(protocol)["plan"]
    check(digest(file_bytes(PILOT)) == plan["known_exploratory_results"]["phase_09_sha256"],
          "pilot costs differ from the frozen provenance hash")
    used = (analysis_path, ANALYSIS / "summary.json", protocol, lock, FIXED / "manifest.json", PILOT, LEDGER,
            PAPER, Path("scripts/audit_result_sources.py"), Path("src/foqfl/protection.py"))
    return report, plan, read(FIXED / "manifest.json"), {p.as_posix(): digest(file_bytes(p)) for p in used}


def measurements(report, plan, fixed_manifest):
    fixed, locked, paired = (report[key] for key in ("fixed", "locked", "paired"))
    test = locked["summary"]
    main = paired["test"]["practical_uniform"]["average_precision"]
    t_bounds = test["paired_guarded_minus_baseline"]["practical_uniform"]["intervals"]["average_precision"]["ci95"]
    dm, dp = (fixed["directional"][key] for key in ("uniform_reference", "practical_uniform"))
    check(dm["defined_pairs"] == dp["defined_pairs"] and main["pairs"] == len(plan["shards"]["primary"]["seeds"])
          and test["completed_cells"] == main["pairs"] * len(CORE), "paired coverage mismatch")
    values = {}

    def add(name, value, locator, style=None):
        formatted = f"{value:,}" if style is None else format(value, style)
        values[name] = {"raw": value, "formatted": formatted, "source": locator}

    fields = {"Qubits": "qubits", "Angles": "angles", "Clients": "clients", "BatchSize": "batch_size",
              "ProxyExamples": "proxy_examples", "TrainRounds": "rounds"}
    for name, key in fields.items():
        add(name, plan["config"][key], f"protocol config.{key}")
    for name, key in (("LearningRate", "learning_rate"), ("Skew", "label_skew_alpha")):
        add(name, plan["config"][key], f"protocol config.{key}", ".1f")
    add("HoldoutSplit", plan["split"]["split_seed"], "protocol split.split_seed")
    add("TestShotsPerRow", plan["evaluation"]["shots_per_row"], "protocol evaluation.shots_per_row")
    add("ScoreThreshold", plan["evaluation"]["malignant_at_or_above"], "protocol evaluation threshold", ".1f")
    add("Cells", plan["training"]["budget_per_round_by_method"]["guarded_box"]["cells"], "frozen production-cell budget")
    code = ast.parse(Path("src/foqfl/protection.py").read_text(encoding="utf-8"))
    signature = next(node.args for node in code.body if isinstance(node, ast.FunctionDef)
                     and node.name == "summarize_pilots")
    default = next(default for arg, default in zip(signature.kwonlyargs, signature.kw_defaults, strict=True)
                   if arg.arg == "round_delta")
    add("RoundDelta", ast.literal_eval(default), "protection.summarize_pilots round_delta default", ".2f")
    add("TestSeeds", main["pairs"], "phase-16 paired AP seed count")
    add("DevSeeds", len(fixed_manifest["seeds"]), "fixed-state manifest seeds")
    add("FullRepeats", fixed_manifest["full_repeats"], "fixed-state manifest full_repeats")
    for label, n in locked["split"]["sizes"].items():
        add(f"{label.title()}Rows", n, f"phase-16 verified {label} split size")
    for name, value, locator in (
        ("CommonStates", fixed["states"], "fixed states"),
        ("CommonDraws", fixed["full_groups"], "fixed full_groups"),
        ("MatchedIncreases", dm["direction_increases"], "fixed matched directional increases"),
        ("PracticalIncreases", dp["direction_increases"], "fixed practical directional increases"),
        ("DefinedPairs", dm["defined_pairs"], "fixed defined directional pairs"),
        ("ForcedUniform", fixed["guard_statuses"].get("forced_uniform", 0), "fixed full draws forced uniform"),
        ("UndefinedDraws", fixed["guard_statuses"].get("undefined_direction", 0), "fixed undefined direction"),
        ("NumericFallbacks", fixed["guard_statuses"].get("numerical_fallback", 0), "fixed numerical fallbacks"),
        ("RoundingFallbacks", fixed["guard_statuses"].get("rounding_fallback", 0), "fixed rounding fallbacks"),
        ("CoveredFamilies", fixed["counts"]["protected_families_covered"], "fixed covered families"),
        ("DefinedFamilies", fixed["counts"]["protected_interval_families"], "fixed defined families"),
        ("CoveredViolations", fixed["counts"]["covered_guard_violations"], "fixed covered guard violations"),
        ("ExactSettings", fixed["counts"]["exact_diagnostic_settings"], "fixed offline exact settings"),
    ):
        add(name, value, f"phase-16 summary {locator}")
    for n, key, style in (("CompletedCells", "completed_cells", None), ("TrainingTotal", "training_shots", None),
                          ("EvaluationTotal", "evaluation_shots", None), ("TrainingTime", "training_seconds", ".2f"),
                          ("EvaluationTime", "evaluation_seconds", ".2f")):
        add(n, test[key], f"locked summary {key}", style)
    for n, value in zip(("APEffect", "APBootLow", "APBootHigh", "APTLow", "APTHigh"),
                        [main["mean"], *main["interval"], *t_bounds], strict=True):
        add(n, 100 * value, f"paired primary AP {n}, converted to percentage points", "+.2f")
    for n, method in zip(("GuardMSE", "MatchedMSE", "PracticalMSE"), CORE, strict=True):
        add(n, fixed["mean_mse"][method], f"phase-16 fixed.mean_mse.{method}", ".5f")
    literal = re.search(r"^HARM_EPSILON = 1e-(\d+)$", Path("scripts/audit_result_sources.py").read_text(), re.M)
    check(literal is not None, "directional tolerance source unavailable")
    add("HarmPower", int(literal[1]), "phase-16 directional tolerance source")
    return values


def table(caption, label, headings, rows):
    return "\n".join((r"\begin{table}[t]", r"\centering", r"\scriptsize",
                      r"\caption{" + caption + "}", r"\label{" + label + "}",
                      r"\begin{tabular}{l" + "r" * (len(headings) - 1) + "}",
                      r"\toprule", " & ".join(headings) + r" \\",
                      r"\midrule", *(" & ".join(row) + r" \\" for row in rows),
                      r"\bottomrule", r"\end{tabular}", r"\end{table}"))


def tables(report, plan):
    fixed, locked = report["fixed"], report["locked"]
    stages = read(PILOT)["shots_per_round"]
    budgets = []
    for method in NAMES:
        row = stages[method]
        amounts = [row["train_forward"], row["validation_forward"] + row["validation_shift"],
                   row["pilot"], row["production"]]
        check(sum(amounts) == plan["config"]["shots_per_round"], "budget mismatch")
        if method in CORE:
            expected = locked["round_budget"][method]
            check(amounts == [expected[k] for k in ("forward", "direction", "pilots", "production")],
                  "frozen and pilot arm budget disagreement")
        budgets.append([NAMES[method], *(f"{v:,}" for v in (*amounts, sum(amounts)))])
    mse = [[NAMES[m], f"{fixed['mean_mse'][m]:.5f}", f"{fixed['mse_per_angle'][m]:.5f}", f"{fixed['normalized_mse'][m]:.3f}"]
           for m in NAMES]
    variance = [[NAMES[base], f"{row['guarded_variance']:.5f}", f"{row['reference_variance']:.5f}",
                 f"{row['mean_directional_change']:+.5f}", f"{row['direction_increases']}/{row['defined_pairs']}"]
                for base, row in fixed["directional"].items()]
    test = locked["summary"]["test_means"]
    holdout = [[NAMES[m], *(f"{test[m][key]:.3f}" for key in ("average_precision", "malignant_recall", "macro_f1"))]
               for m in CORE]
    items = (
        ("All-in measurements per training round", "tab:budget", ("Method", "Fwd.", "Dir.", "Pilot", "Prod.", "Total"), budgets, "phase-09 stage summary checked against frozen protocol"),
        ("Common-state gradient MSE", "tab:mse", ("Method", "Summed", "Per angle", "Normalized"), mse, "phase-16 fixed MSE"),
        ("Exact conditional protected variance", "tab:variance", ("Uniform", "Guarded", "Reference", r"$\Delta$", "Increases"), variance, "phase-16 fixed directional audit"),
        ("Locked holdout means over paired seeds", "tab:holdout", ("Method", "AP", "Malig. recall", "Macro-F1"), holdout, "locked endpoint means"),
    )
    return ("\n\n".join(table(*item[:4]) for item in items) + "\n").encode(), {
        i[1]: {"headings": i[2], "rows": i[3], "source": i[4]} for i in items
    }


def manuscript_files():
    text = PAPER.read_text(encoding="utf-8")
    bib, reviewed = bibliography(text)
    report, plan, fixed, chain = sources()
    numbers = measurements(report, plan, fixed)
    tab_text, tab_audit = tables(report, plan)
    check(set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", text)) <= set(re.findall(
        r"\\label\{([^}]+)\}", text + tab_text.decode())), "unresolved LaTeX label")
    check(all(rf"\{key}" in text for key in numbers), "unused measured-number macro")
    macros = "\n".join(rf"\newcommand{{\{key}}}{{{v['formatted']}}}" for key, v in numbers.items()) + "\n"
    files = {"paper.tex": file_bytes(PAPER), "sources.csv": file_bytes(LEDGER),
             "generated/evidence.tex": macros.encode(), "generated/tables.tex": tab_text,
             "generated/references.bib": bib, **{f"generated/{name}": file_bytes(ANALYSIS / name) for name in FIGURES}}
    files["evidence.json"] = encoded({
        "status": "passed", "study": "simulated WDBC", "inputs": chain, "source_review": reviewed,
        "values": numbers, "tables": tab_audit, "analysis_id": ANALYSIS.name,
        "figure_hashes": {name: digest(files[f"generated/{name}"]) for name in FIGURES},
    })
    return files


def build(root):
    files = manuscript_files()
    run = root / digest(encoded({name: digest(data) for name, data in files.items()}))[:24]
    run.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        path = run / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            file.write(data)
    return run


def verify(run):
    files = manuscript_files()
    for name, data in files.items():
        check(file_bytes(run / name) == data, f"built source differs: {name}")
    if (run / "paper.pdf").exists():
        log = (run / "paper.log").read_text(encoding="utf-8", errors="replace")
        bbl = (run / "paper.bbl").read_text(encoding="utf-8")
        actual = re.findall(r"\\bibitem\s*(?:\[[^]]*\])?\{([^}]+)\}", bbl)
        expected = json.loads(files["evidence.json"])["source_review"]["cited_keys"]
        check(file_bytes(run / "paper.pdf").startswith(b"%PDF-") and sorted(actual) == expected,
              "compiled bibliography or PDF failed verification")
        check(not re.search(r"(?:Citation|Reference).*undefined|undefined (?:citations|references)", log, re.I),
              "compiled log contains unresolved citations or references")
        print(f"Verified the PDF and all {len(actual)} compiled references")
    print(f"Validated {len(files)} manuscript source artifacts in {run}")
    return files


def package(run, target):
    files = verify(run)
    if (run / "paper.pdf").exists():
        files["paper.pdf"] = file_bytes(run / "paper.pdf")
        files["paper.bbl"] = file_bytes(run / "paper.bbl")
    files["REPRODUCE.md"] = (
        "# Local manuscript\n\nCompile paper.tex from this directory with Tectonic and an IEEEtran bundle. "
        "The evidence register lists numerical macros, table cells, figure hashes and source hashes. "
        "The source register identifies access limitations. Keep this package local.\n"
    ).encode()
    files["manifest.json"] = encoded({n: digest(b) for n, b in files.items()})
    target.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(target, "x") as archive:
        for name, data in sorted(files.items()):
            entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(target) as archive:
        check(archive.testzip() is None and archive.namelist() == sorted(files)
              and all(archive.read(name) == data for name, data in files.items()), "archive verification failed")
    print(f"Verified {len(files)} archive entries in {target}")
    print(f"Archive SHA-256 {digest(file_bytes(target))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("build")
    make.add_argument("--results-dir", type=Path, default=Path("results/manuscript"))
    for command in ("verify", "package"):
        child = commands.add_parser(command)
        child.add_argument("run", type=Path)
        if command == "package":
            child.add_argument("archive", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        path = build(args.results_dir)
        verify(path)
        print(f"Manuscript source -> {path}")
    elif args.command == "verify":
        verify(args.run)
    else:
        package(args.run, args.archive)


if __name__ == "__main__":
    main()
