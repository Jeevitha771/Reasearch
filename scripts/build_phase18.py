"""Build and verify Phase 18 vector figures and a separate manuscript preview."""

import argparse
from importlib.metadata import version
from pathlib import Path
import re

from PIL import Image

from foqfl.evaluation import status_panel

from .build_manuscript import ANALYSIS, PAPER, check, digest, encoded, file_bytes, manuscript_files, read
from .phase18_evidence import CIRCUIT, DEVELOPMENT, PANEL, SHARD, collect, verify_hash
from .phase18_plots import BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, PLOTS, PNG_DPI, export


DEFAULT_OUTPUT = Path("results/phase18")
FIGURE_SOURCES = {
    "architecture": {
        "source": ["src/foqfl/data.py", "src/foqfl/federated.py", "src/foqfl/evaluation.py",
                   str(PANEL / "protocol.json")],
        "derivation": "Diagram of the implemented WDBC preparation, guarded round and locked final readout.",
    },
    "pennylane-circuit": {
        "source": ["src/foqfl/quantum.py", str(CIRCUIT)],
        "derivation": "Queue the actual ansatz and probability measurement in a PennyLane tape. "
                      "Use symbolic feature and angle labels. Verify the gate order and wires against the receipt.",
    },
    "hospital-class-distribution": {
        "source": ["Archived seed-11 distribution.csv and indices.json", str(SHARD / "run-manifest.json")],
        "derivation": "Counts per simulated training hospital. Verify site size, membership and training labels.",
    },
    "training-batch-loss": {
        "source": [str(SHARD / "training-seal.json"), "Archived training indices and public WDBC training labels"],
        "derivation": "Using the sealed training-forward counts and replayed batch identities, estimate each "
                      "pre-update half squared loss as 2*K*(K-1)/(n*(n-1)), where K is the count of Pauli "
                      "outcomes disagreeing with the label. Take the training-size-weighted batch mean. "
                      "Plot unsmoothed means and pointwise 95% bootstrap intervals over the ten paired seeds.",
        "resampling": {"seed": BOOTSTRAP_SEED, "replicates": BOOTSTRAP_REPLICATES, "percentiles": [2.5, 97.5]},
    },
    "development-validation": {
        "source": [str(DEVELOPMENT / "summary.json"), str(DEVELOPMENT / "seed-*/METHOD/round-*.json")],
        "derivation": "Use recorded exact-simulator development validation metrics at initialization and after "
                      "each update, for all five pilot methods. Plot mean and descriptive min-max across three "
                      "paired split seeds. Validation metric pool is separate from the direction proxy pool.",
    },
    "measurement-budget": {
        "source": [str(SHARD / "training-seal.json"), str(PANEL / "protocol.json")],
        "derivation": "Reconcile actual shots in all 900 sealed ledgers. Group validation-forward and validation-"
                      "shift shots as the proxy stage. Hatching marks unused but charged matched-uniform overhead.",
    },
    "protected-directional-variance": {
        "source": [str(ANALYSIS / "summary.json")],
        "derivation": "Use audited fixed-state exact conditional variance changes. Plot the recorded seed means "
                      "and the zero-difference line, with counts above the 1e-12 cutoff across defined draws.",
    },
    "shot-allocation": {
        "source": [str(SHARD / "training/seed-101/METHOD/round-0000.json"), str(SHARD / "training-seal.json")],
        "derivation": "Use the smallest locked training seed and first round for every method. Sum actual "
                      "production shots over both signs and all sampled examples within hospital and angle.",
    },
    "holdout-confusion": {
        "source": [str(SHARD / "test-results/seed-*.json"), str(SHARD / "completion-lock.json")],
        "derivation": "Average the ten sealed confusion count matrices by method at the locked threshold. "
                      "Show percentages by true class and mean counts per seed on the same repeated cohort.",
    },
}


def replace_once(text, old, new):
    check(text.count(old) == 1, f"preview source anchor missing or repeated: {old[:80]}")
    return text.replace(old, new, 1)


def figure(name, label, caption, *, wide=False):
    environment = "figure*" if wide else "figure"
    width = r"\textwidth" if wide else r"\columnwidth"
    return "\n".join((
        rf"\begin{{{environment}}}[t]", r"\centering",
        rf"\includegraphics[width={width}]{{figures/{name}.pdf}}",
        rf"\caption{{{caption}}}", rf"\label{{fig:{label}}}", rf"\end{{{environment}}}",
    ))


def preview(original):
    def replace_figure(text, name, replacement):
        pattern = r"\\begin\{figure\*?\}\[t\](?:(?!\\end\{figure\*?\}).)*\\label\{fig:" + name
        found = re.findall(pattern + r"\}\s*\\end\{figure\*?\}", text, re.S)
        check(len(found) == 1, f"preview could not locate the {name} figure")
        return replace_once(text, found[0], replacement)

    tex = replace_figure(original, "flow", figure(
        "architecture", "flow",
        r"Implemented WDBC pipeline from the frozen cohort split to final readout. "
        r"The guarded round uses independent training-forward, proxy, pilot and production measurements. "
        r"The server broadcasts the updated shared parameters. The holdout enters only final scoring.", wide=True,
    ))
    tex = replace_figure(tex, "common", figure(
        "protected-directional-variance", "common",
        r"Exact conditional production variance along the estimated direction. Points are means of paired "
        r"guarded-minus-reference differences within each development seed. The dashed line marks zero. "
        r"Increases count changes above the audit cutoff among the 268 defined draws for each reference.",
    ))
    tex = replace_once(tex, "shows seed-level normalized errors and conditional variance contrasts.",
                       "shows seed-level conditional variance contrasts.")
    tex = replace_once(tex, "\\paragraph{Round pseudocode}",
                       "Figure~\\ref{fig:flow} shows the simulated system and round data flow.\n\n\\paragraph{Round pseudocode}")
    protocol_figures = "\n\n".join((
        figure("pennylane-circuit", "circuit",
               "PennyLane WDBC ansatz queued by the implemented circuit. Four input angles encode the features. "
               "Two layers apply independent Y rotations and an ordered CNOT ring. The simulator samples "
               "the Z-basis outcome distribution on wire 3.", wide=True),
        figure("hospital-class-distribution", "hospitals",
               r"Training class counts by simulated hospital for the locked WDBC cohort. The Dirichlet "
               r"label-skew partition used a concentration of 0.1 and split and hospital seed \HoldoutSplit{}."),
    ))
    tex = replace_once(tex, r"Table~\ref{tab:budget} distinguishes",
                       "Figures~\\ref{fig:circuit} and~\\ref{fig:hospitals} show the implemented circuit "
                       "and the locked cohort's simulated training sites.\n\n" + protocol_figures
                       + "\n\n" + r"Table~\ref{tab:budget} distinguishes")
    measures = "\n\n".join((
        figure("measurement-budget", "measurements",
               "Actual per-round training shots across the 900 locked checkpoints. Every method used 2,000 "
               "shots per round. Hatched stages were measured and discarded by matched uniform."),
        figure("shot-allocation", "allocation",
               r"Recorded production shots at the first round of locked training seed 101, with the same "
               r"selection for all methods. Each cell sums shots at both parameter-shift signs for one "
               r"hospital and angle. The scale is common across methods."),
        r"Figures~\ref{fig:measurements} and~\ref{fig:allocation} show the recorded budget and one "
        r"paired example of the per-client allocation.",
    ))
    tex = replace_once(tex, r"\subsection{Locked holdout and measured costs}",
                       measures + "\n\n" + r"\subsection{Locked holdout and measured costs}")
    training = "\n\n".join((
        r"\subsection{Training and development validation trajectories}",
        r"Figure~\ref{fig:loss} estimates the pre-update loss on each sampled training batch from the recorded "
        r"forward outcome counts. For $n$ shots with $K$ outcomes disagreeing with the signed label, "
        r"$2K(K-1)/[n(n-1)]$ estimates half the squared Pauli residual without the plug-in shot bias. "
        r"Client batch means use the same training-size weights as the gradient. Changing batches contribute "
        r"to the round-to-round fluctuations.",
        figure("training-batch-loss", "loss",
               "Pre-update training-batch loss across ten paired seeds of the locked run. Lines are unsmoothed "
               "means. Shading is the pointwise 95\\% bootstrap interval over seeds on the fixed cohort."),
        r"The locked training run omitted per-round validation scoring. Figure~\ref{fig:validation} uses the "
        r"earlier exploratory WDBC pilot, whose validation metric pool was separate from the direction proxy pool.",
        figure("development-validation", "validation",
               "Recorded exact-simulator validation metrics in the development pilot at initialization and after "
               "each update. Curves are means across three paired split seeds on 60 validation cases per split. "
               "Shading spans the observed seed range.", wide=True),
    ))
    tex = replace_once(tex, r"\subsection{Shared-state error and protected variance}",
                       training + "\n\n" + r"\subsection{Shared-state error and protected variance}")
    holdout = "\n\n".join((
        r"Figure~\ref{fig:confusion} summarizes the recorded confusion matrices at the fixed threshold. "
        r"The retained evaluation files contain aggregate counts and AP. Precision--recall and ROC curves "
        r"would require the case-level score ordering.",
        figure("holdout-confusion", "confusion",
               r"Locked WDBC confusion matrices with malignant predictions at score \ScoreThreshold{} or higher. "
               r"Each cell shows the percentage within a true class and the mean count per training seed "
               r"in parentheses. The same \TestRows{} held-out cases were scored by each of the "
               r"\TestSeeds{} paired runs per method.", wide=True),
    ))
    return replace_once(tex, r"\section{Limitations, Ethics, and Availability}",
                        holdout + "\n\n" + r"\section{Limitations, Ethics, and Availability}")


def build(output):
    check(not output.exists(), f"use a fresh output directory: {output}")
    data, inputs, label_hash = collect()
    base = manuscript_files()
    base["preview.tex"] = preview(base.pop("paper.tex").decode("utf-8")).encode("utf-8")
    base["figure-data.json"] = encoded(data)
    output.mkdir(parents=True)
    for name, contents in base.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    export(output / "figures", data)
    tracked_code = ("scripts/build_phase18.py", "scripts/phase18_evidence.py", "scripts/phase18_plots.py",
                    "src/foqfl/quantum.py", "src/foqfl/data.py", "src/foqfl/federated.py", "src/foqfl/evaluation.py")
    outputs = [*base, *(f"figures/{name}.{ext}" for name in PLOTS for ext in ("pdf", "png"))]
    provenance = {
        "study": "WDBC simulation", "phase": 18, "png_dpi": PNG_DPI,
        "environment": {dep: version(dep) for dep in ("matplotlib", "numpy", "pennylane", "scikit-learn")},
        "figures": FIGURE_SOURCES,
        "inputs": {**inputs, **{name: digest(file_bytes(name)) for name in tracked_code},
                   PAPER.as_posix(): digest(file_bytes(PAPER))},
        "training_labels_sha256": label_hash,
        "output_sha256": {name: digest(file_bytes(output / name)) for name in outputs},
        "unavailable": {
            "locked_validation_trajectories": "Locked training checkpoints contain no validation metrics.",
            "fixed_training_set_loss": "Only sampled training-forward measurements are available across rounds.",
            "precision_recall_and_roc": "The locked test and development validation results save metrics and "
                                       "confusion counts but omit case-level scores.",
        },
        "test_evaluations_performed": 0,
    }
    (output / "provenance.json").write_bytes(encoded(provenance))
    print(f"Built {len(PLOTS)} vector PDFs and {len(PLOTS)} {PNG_DPI}-dpi PNGs in {output / 'figures'}")


def verify(output):
    provenance = read(output / "provenance.json")
    for name, checksum in provenance["inputs"].items():
        verify_hash(Path(name), checksum)
    check(status_panel(PANEL)["status"] == "complete", "locked training and test hashes failed verification")
    for name, checksum in provenance["output_sha256"].items():
        verify_hash(output / name, checksum)
    tex = (output / "preview.tex").read_text(encoding="utf-8")
    for name in PLOTS:
        pdf = file_bytes(output / "figures" / f"{name}.pdf")
        check(pdf.startswith(b"%PDF-") and not re.search(rb"/Subtype\s*/Image\b", pdf)
              and tex.count(f"figures/{name}.pdf") == 1, f"figure is missing, rasterized or unused: {name}")
        with Image.open(output / "figures" / f"{name}.png") as png:
            png.verify()
            check(png.width >= 2_000 and all(abs(dpi-PNG_DPI) < .1 for dpi in png.info["dpi"]),
                  f"invalid publication PNG resolution: {name}")
    evidence = read(output / "evidence.json")
    check(file_bytes(output / "preview.pdf").startswith(b"%PDF-"), "preview PDF has not been compiled")
    log = (output / "preview.log").read_text(encoding="utf-8", errors="replace")
    bibliography = (output / "preview.bbl").read_text(encoding="utf-8")
    keys = re.findall(r"\\bibitem\s*(?:\[[^}]+\])?\{([^}]+)\}", bibliography)
    check(sorted(keys) == evidence["source_review"]["cited_keys"]
          and not re.search(r"(?:Citation|Reference).*undefined|undefined (?:citations|references)", log, re.I),
          "preview references are incomplete")
    print(f"Verified {len(PLOTS)} vector/PNG pairs, original inputs, the locked panel, and {len(keys)} preview references")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    (build if args.command == "build" else verify)(args.output)


if __name__ == "__main__":
    main()
