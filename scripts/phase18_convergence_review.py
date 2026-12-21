"""Audit and revise Figures 4 and 5 using the frozen Phase 18 inputs."""

import argparse
import csv
from io import BytesIO, StringIO
from itertools import combinations
from pathlib import Path
import re

import numpy as np
from PIL import Image

from foqfl.randomness import Stream, rng

from . import build_phase18
from .build_manuscript import check, digest, encoded, file_bytes, read
from .phase18_convergence_plots import (
    GUARD, loss_full, loss_paired, save, seed_bootstrap, validation_full, validation_paired, zoom_window,
)
from .phase18_evidence import DEVELOPMENT, METRICS, SHARD, collect, verify_hash
from .phase18_plots import BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, PLOTS, PNG_DPI, STYLE, plt


PREVIOUS = Path("results/phase18")
OUTPUT = Path("results/phase18-convergence-review")
ORIGINAL = ("training-batch-loss", "development-validation")
EXTRA = ("training-loss-paired-differences", "validation-paired-differences")


def extract(data):
    def stack(methods, seeds, length):
        check(len(seeds) == len(set(seeds)), "duplicate seed identifiers")
        arrays = {}
        for method in STYLE:
            if method in methods:
                values = methods[method]
                check(set(values) == set(map(str, seeds)), f"unpaired seed set for {method}")
                array = np.array([values[str(seed)] for seed in seeds], dtype=float)
                check(array.shape == (len(seeds), length) and np.isfinite(array).all(),
                      f"nonfinite or incomplete trajectory for {method}")
                arrays[method] = array
        check(set(arrays) == set(methods), "unexpected plotted method")
        return arrays

    dev = data["validation"]
    return {
        "training_loss": stack(data["loss"], data["seeds"], data["rounds"]),
        **{metric: stack(
            {method: {seed: row[metric] for seed, row in by_seed.items()}
             for method, by_seed in dev["metrics"].items()}, dev["seeds"], dev["rounds"]+1,
        ) for metric in METRICS},
    }


def audit_checkpoints(folder, seeds, methods, rounds):
    initial_digests, batch_digests, parameter_digests = {}, {}, {}
    exact_updates = {f"{a}/{b}": 0 for a, b in combinations(methods, 2)}
    for seed in seeds:
        trajectories = {}
        batches_by_method = {}
        for method in methods:
            records = [read(folder / f"seed-{seed}" / method / f"round-{r:04d}.json")["round"]
                       for r in range(rounds)]
            initial = records[0]["theta_old"]
            expected = rng(seed, Stream.INITIALIZATION, 0).uniform(-.5, .5, len(initial)).tolist()
            check(initial == expected, f"initialization differs from configured seed {seed} for {method}")
            initial_digests[str(seed)] = digest(encoded(initial))
            for r, record in enumerate(records):
                check((record["seed"], record["method"], record["round_index"]) == (seed, method, r),
                      "checkpoint does not belong to the requested seed and method")
            batches_by_method[method] = [r["batch_digest"] for r in records]
            trajectories[method] = [r["theta_new"] for r in records]
        check(all(batches == batches_by_method[GUARD] for batches in batches_by_method.values()),
              f"paired methods use different batches for seed {seed}")
        batch_digests[str(seed)] = digest(encoded(batches_by_method[GUARD]))
        parameter_digests[str(seed)] = {method: digest(encoded(v)) for method, v in trajectories.items()}
        for a, b in combinations(methods, 2):
            exact_updates[f"{a}/{b}"] += sum(x == y for x, y in zip(trajectories[a], trajectories[b], strict=True))
    check(len(set(initial_digests.values())) == len(seeds) and len(set(batch_digests.values())) == len(seeds),
          "different seed IDs reused an initialization or an entire batch sequence")
    return {"initialization_sha256_by_seed": initial_digests, "batches_sha256_by_seed": batch_digests,
            "parameter_trajectory_sha256_by_seed_and_method": parameter_digests,
            "identical_parameter_updates_by_pair": exact_updates, "paired_updates_per_pair": len(seeds)*rounds}


def reproduce_original(data):
    """Compare the rendered artifacts, including the old method-to-color mapping."""
    hashes = {}
    limits = {}
    for name in ORIGINAL:
        fig = PLOTS[name](data)
        limits[name] = list(fig.axes[0].get_ylim())
        for ext, options in (("pdf", {"metadata": {"CreationDate": None, "ModDate": None}}),
                             ("png", {"dpi": PNG_DPI})):
            stream = BytesIO()
            fig.savefig(stream, format=ext, **options)
            relative = f"figures/{name}.{ext}"
            value = digest(stream.getvalue())
            verify_hash(PREVIOUS / relative, value)
            hashes[relative] = value
        plt.close(fig)
    return hashes, limits


def contrast_statistics(all_series):
    rows, paired = [], {}
    for metric, series in all_series.items():
        loss = metric == "training_loss"
        offset, scale = (1, 1) if loss else (0, 100)
        paired[metric] = {}
        for a, b in combinations(series, 2):
            x, y = series[a], series[b]
            check(not np.shares_memory(x, y), f"methods {a}, {b} share trajectory storage")
            difference = (x-y)*scale
            mean = difference.mean(axis=0)
            absolute = np.abs(mean)
            maximum = int(np.argmax(absolute))
            rows.append({
                "metric": metric, "method_a": a, "method_b": b,
                "units": "loss" if loss else "percentage points", "paired_seeds": len(x),
                "round_points": x.shape[1], "mean_signed_difference": float(mean.mean()),
                "mean_absolute_difference_of_mean_curves": float(absolute.mean()),
                "max_absolute_difference_of_mean_curves": float(absolute[maximum]),
                "round_of_first_max_absolute_difference": maximum+offset,
                "mean_absolute_seed_round_difference": float(np.abs(difference).mean()),
                "max_absolute_seed_round_difference": float(np.abs(difference).max()),
                "exact_ties_seed_rounds": int(np.count_nonzero(difference == 0)),
                "identical_seed_trajectories": int(np.count_nonzero(np.all(difference == 0, axis=1))),
            })
            if a == GUARD:
                low, high = seed_bootstrap(difference) if loss else (difference.min(axis=0), difference.max(axis=0))
                paired[metric][b] = {"mean": mean.tolist(), "lower": low.tolist(), "upper": high.tolist(),
                                     "seed_differences": difference.tolist()}
    return rows, paired


def manuscript_update(source):
    def caption(tex, label, description):
        pattern = r"\\caption\{[^\n]*\}\n\\label\{fig:" + label + r"\}"
        matches = re.findall(pattern, tex)
        check(len(matches) == 1, f"missing prior caption for {label}")
        return build_phase18.replace_once(tex, matches[0], rf"\caption{{{description}}}" + "\n"
                                          + rf"\label{{fig:{label}}}")

    text = caption(source, "loss", r"Pre-update training-batch loss across ten paired seeds of the locked run. "
                   r"Lines are unsmoothed means, and markers show selected recorded rounds. Shading is the "
                   r"pointwise 95\% bootstrap interval over seeds on the fixed cohort. The inset enlarges "
                   r"the marked rounds and shows the same means. The small differences on the full scale are genuine.")
    text = caption(text, "validation", r"Exact-simulator validation metrics in the exploratory pilot at "
                   r"initialization and after each update. Means and observed seed ranges use three paired "
                   r"splits, each with 60 reporting cases. Methods share an initialization within each split. "
                   r"Many thresholded outcomes tie across methods. Insets enlarge the marked windows and "
                   r"show the same means.")
    paired = "\n\n".join((
        r"Methods share initial parameters and batch draws within each seed. "
        r"Figures~\ref{fig:loss-paired} and~\ref{fig:validation-paired} show the roundwise guarded-minus-baseline "
        r"differences computed within seeds before averaging. The stepwise validation metrics can tie even "
        r"when methods follow different parameter trajectories.",
        build_phase18.figure(EXTRA[0], "loss-paired",
                             r"Guarded minus each baseline for pre-update sampled training-batch loss. "
                             r"The dashed line marks zero. Ribbons are pointwise 95\% percentile intervals "
                             r"for the mean over ten paired training seeds."),
        build_phase18.figure(EXTRA[1], "validation-paired",
                             r"Development validation contrasts in percentage points at recorded updates. "
                             r"Each curve is the mean of the Guarded-minus-baseline differences. Shading is "
                             r"the observed range over the three paired splits. Rows share a scale across "
                             r"the four baselines. Dashed lines mark zero.", wide=True),
    ))
    anchor = r"\subsection{Shared-state error and protected variance}"
    return build_phase18.replace_once(text, anchor, paired + "\n\n" + anchor)


def build(output):
    check(not output.exists(), f"use a fresh revision directory: {output}")
    build_phase18.verify(PREVIOUS)
    old = read(PREVIOUS / "provenance.json")
    data, inputs, training_labels = collect()
    check(file_bytes(PREVIOUS / "figure-data.json") == encoded(data), "saved curves disagree with source artifacts")
    check(old["training_labels_sha256"] == training_labels, "training labels differ from Phase 18")
    original_hashes, limits = reproduce_original(data)
    all_series = extract(data)
    training = all_series["training_loss"]
    dev = {metric: all_series[metric] for metric in METRICS}
    trial = data["validation"]
    locked_audit = audit_checkpoints(SHARD / "training", data["seeds"], training, data["rounds"])
    dev_audit = audit_checkpoints(DEVELOPMENT, trial["seeds"], dev[METRICS[0]], trial["rounds"])
    rows, contrasts = contrast_statistics(all_series)
    loss_rounds = np.arange(1, data["rounds"]+1)
    dev_rounds = np.arange(trial["rounds"]+1)
    windows = {"training_loss": zoom_window(loss_rounds, training, 5),
               **{key: zoom_window(dev_rounds, value, 7) for key, value in dev.items()}}
    report = {
        "old_plot_sha256_verified_by_reproduction": original_hashes,
        "figure_data_reconstructed_byte_for_byte": True,
        "original_axis_limits": limits,
        "pairwise_differences": rows,
        "seed_audit": {"locked_training": locked_audit, "development_validation": dev_audit},
        "inset_rounds": windows,
        "inset_rule": "Largest mean between-method spread relative to vertical range among contiguous five-"
                      "round loss windows and seven-update validation windows. Ties use the first window.",
    }
    output.mkdir(parents=True)
    replaced = {f"figures/{name}.{ext}" for name in ORIGINAL for ext in ("pdf", "png")}
    for name in old["output_sha256"]:
        if name not in replaced and name != "preview.tex":
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(file_bytes(PREVIOUS / name))
    figures = output / "figures"
    save(loss_full(loss_rounds, training, windows["training_loss"], limits[ORIGINAL[0]]), figures, ORIGINAL[0])
    save(validation_full(dev_rounds, dev, windows), figures, ORIGINAL[1])
    save(loss_paired(loss_rounds, contrasts["training_loss"]), figures, EXTRA[0])
    save(validation_paired(dev_rounds, {key: contrasts[key] for key in METRICS}), figures, EXTRA[1])
    source = file_bytes(PREVIOUS / "preview.tex").decode()
    (output / "preview.tex").write_bytes(manuscript_update(source).encode())
    (output / "convergence-audit.json").write_bytes(encoded(report))
    (output / "paired-contrasts.json").write_bytes(encoded({
        "seed_order": {"training_loss": data["seeds"], "validation": trial["seeds"]},
        "rounds": {"training_loss": loss_rounds.tolist(), "validation": dev_rounds.tolist()},
        "training_loss_band": "pointwise 95% percentile bootstrap of paired seed means",
        "training_loss_bootstrap": {"seed": BOOTSTRAP_SEED, "replicates": BOOTSTRAP_REPLICATES},
        "validation_band": "observed paired split min-max",
        "contrasts": contrasts,
    }))
    table = StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    (output / "pairwise-differences.csv").write_bytes(table.getvalue().encode())
    paths = sorted(path for path in output.rglob("*") if path.is_file())
    tracked = [Path(__file__).resolve(), Path(__file__).with_name("phase18_convergence_plots.py").resolve(),
               PREVIOUS / "preview.pdf", PREVIOUS / "provenance.json"]
    provenance = {
        "phase": 18, "revision": "convergence audit",
        "inputs": {**inputs, **{path.resolve().relative_to(Path.cwd()).as_posix(): digest(file_bytes(path))
                                for path in tracked}},
        "output_sha256": {path.relative_to(output).as_posix(): digest(file_bytes(path)) for path in paths},
        "png_dpi": PNG_DPI, "revised_figures": ORIGINAL, "added_figures": EXTRA,
        "test_evaluations_performed": 0,
    }
    (output / "provenance.json").write_bytes(encoded(provenance))
    print(f"Audited {len(rows)} method-pair comparisons and wrote the convergence revision to {output}")


def verify(output):
    provenance = read(output / "provenance.json")
    build_phase18.verify(PREVIOUS)
    for name, checksum in provenance["inputs"].items():
        verify_hash(Path(name), checksum)
    for name, checksum in provenance["output_sha256"].items():
        verify_hash(output / name, checksum)
    log = (output / "preview.log").read_text(encoding="utf-8", errors="replace")
    check(file_bytes(output / "preview.pdf").startswith(b"%PDF-"), "missing compiled manuscript preview")
    for name in (*PLOTS, *EXTRA):
        relative = f"figures/{name}.pdf"
        vector = file_bytes(output / relative)
        check(vector.startswith(b"%PDF-") and not re.search(rb"/Subtype\s*/Image\b", vector)
              and f"<use {relative}>" in log, f"missing or rasterized compiled figure {name}")
        with Image.open(output / "figures" / f"{name}.png") as png:
            png.verify()
            check(png.width >= 2000 and all(abs(dpi-PNG_DPI) < .1 for dpi in png.info["dpi"]),
                  f"invalid PNG resolution for {name}")
    bibliography = (output / "preview.bbl").read_text(encoding="utf-8")
    expected = read(output / "evidence.json")["source_review"]["cited_keys"]
    keys = re.findall(r"\\bibitem\s*(?:\[[^}]+\])?\{([^}]+)\}", bibliography)
    check(sorted(keys) == expected
          and not re.search(r"(?:Citation|Reference).*undefined|undefined (?:citations|references)", log, re.I),
          "unresolved preview references")
    print(f"Verified the previous preview, {len(PLOTS)+len(EXTRA)} vector/PNG pairs and {len(keys)} references")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    (build if args.command == "build" else verify)(args.output)


if __name__ == "__main__":
    main()
