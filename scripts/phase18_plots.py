"""IEEE-column figure layouts for the Phase 18 WDBC audit."""

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pennylane as qml

from foqfl.quantum import N_ANGLES, N_QUBITS, READOUT, ansatz

from .build_manuscript import check, read
from .phase18_evidence import CIRCUIT, METHODS, METRICS, STAGES


COL = 3.5
WIDE = 7.12
PNG_DPI = 600
BOOTSTRAP_SEED = 18018
BOOTSTRAP_REPLICATES = 10_000
INK = "#172536"
GRID = "#DCE3EB"
GRAY = "#506175"
STYLE = {
    "guarded_box": ("Guarded", "#1E5BA6", "-"),
    "uniform_reference": ("Matched uniform", "#546478", "--"),
    "practical_uniform": ("Practical uniform", "#007E70", "-."),
    "trace_reference": ("Matched trace", "#A65318", ":"),
    "practical_trace": ("Practical trace", "#8D468B", (0, (5, 2, 1, 2, 1, 2))),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "axes.titleweight": "bold", "xtick.labelsize": 8, "ytick.labelsize": 8,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": GRAY, "axes.linewidth": .65, "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": .55, "axes.axisbelow": True, "legend.fontsize": 8,
    "legend.frameon": False, "pdf.fonttype": 42, "mathtext.fontset": "dejavusans",
})


def architecture(_):
    fig, ax = plt.subplots(figsize=(WIDE, 4.25))
    fig.subplots_adjust(left=.01, right=.99, bottom=.02, top=.98)
    ax.set(xlim=(0, 10), ylim=(0, 6.15))
    ax.axis("off")
    x1, x2, x3, x4 = 1.12, 3.51, 5.90, 8.29
    top, middle, lower, bottom = 5.55, 4.05, 2.52, 1.00
    half_w, half_h = 1.045, .44
    colors = {"data": "#F0F3F7", "train": "#EAF2FC", "guard": "#EEEFFA",
              "production": "#E5F4F0", "test": "#FBF1E6"}
    boxes = [
        (x1, top, "data", "WDBC\nFixed cohort split"),
        (x2, top, "data", "Training-fit scaler,\nPCA and angle map"),
        (x3, top, "train", "3 simulated hospitals\nNon-IID training batches"),
        (x4, top, "train", "Training forward shots\nand shift pilots"),
        (x1, middle, "test", "Frozen holdout\n86 cases"),
        (x2, middle, "guard", "Malignant validation\nproxy shots"),
        (x3, middle, "guard", "Trace estimate and\ndirectional bounds"),
        (x4, middle, "guard", "Budget and box guard\nInteger audit or fallback"),
        (x4, lower, "production", "Fresh production shots\nat both shift signs"),
        (x3, lower, "production", "Client means of\nestimated loss gradients"),
        (x2, lower, "production", "Server SGD update\nTraining-size weights"),
        (x2, bottom, "data", "Final shared model\nSeal training records"),
        (x1, bottom, "test", "Final holdout scoring\nLocked metrics"),
    ]
    for x, y, kind, label in boxes:
        ax.add_patch(FancyBboxPatch((x-half_w, y-half_h), 2*half_w, 2*half_h,
                                    boxstyle="round,pad=0.025,rounding_size=.09",
                                    edgecolor=GRAY, facecolor=colors[kind], linewidth=.75, zorder=2))
        ax.text(x, y, label, ha="center", va="center", fontsize=8, linespacing=1.18, zorder=3)

    def arrow(points, *, dashed=False):
        line = "--" if dashed else "-"
        xy = np.asarray(points)
        if len(xy) > 2:
            ax.plot(*xy[:-1].T, color=GRAY, linewidth=.85, linestyle=line, zorder=1)
        ax.add_patch(FancyArrowPatch(xy[-2], xy[-1], arrowstyle="-|>", mutation_scale=9,
                                     color=GRAY, lw=.85, linestyle=line, shrinkA=0, shrinkB=0, zorder=1))

    for a, b, y in [(x1, x2, top), (x2, x3, top), (x3, x4, top),
                    (x2, x3, middle), (x3, x4, middle), (x4, x3, lower), (x3, x2, lower),
                    (x2, x1, bottom)]:
        side = np.sign(b-a) * half_w
        arrow([(a+side, y), (b-side, y)])
    for x, start, end in [(x1, top, middle), (x2, top, middle), (x4, middle, lower),
                          (x2, lower, bottom), (x1, middle, bottom)]:
        arrow([(x, start-half_h), (x, end+half_h)])
    elbow = (top+middle)/2
    arrow([(x4, top-half_h), (x4, elbow), (x3, elbow), (x3, middle+half_h)])
    route = x2 + .65
    arrow([(route, lower-half_h), (route, 1.75), (9.73, 1.75), (9.73, top),
           (x4+half_w, top)], dashed=True)
    ax.text(6.63, 1.6, "Broadcast updated angles for the next round",
            color=GRAY, ha="center", va="top", fontsize=8)
    ax.text(.18, .24, "Holdout scoring uses the frozen train-fit transform after the last update.",
            color=GRAY, fontsize=8)
    return fig


def circuit(_):
    manifest = read(CIRCUIT)["ansatz"]

    def program(x, theta):
        ansatz(x, theta)
        return qml.probs(wires=READOUT)

    input_tokens = np.arange(N_QUBITS) + 1
    parameter_tokens = np.arange(N_ANGLES) + 1 + N_QUBITS
    tape = qml.tape.make_qscript(program)(input_tokens, parameter_tokens)
    check(len(tape.measurements) == 1 and list(tape.measurements[0].wires) == [READOUT]
          and manifest["readout"] == f"Z({READOUT})" and manifest["qubits"] == N_QUBITS
          and manifest["angles"] == N_ANGLES and manifest["encoding"] == "RY",
          "drawn PennyLane circuit differs from the verified circuit manifest")
    expected_ops = [("RY", [wire]) for wire in range(N_QUBITS)]
    for _ in range(manifest["layers"]):
        expected_ops += [("RY", [wire]) for wire in range(N_QUBITS)]
        expected_ops += [("CNOT", edge) for edge in manifest["ring"]]
    check([(op.name, list(op.wires)) for op in tape.operations] == expected_ops,
          "PennyLane gate order or wiring changed")

    fig, ax = plt.subplots(figsize=(WIDE, 2.25), layout="constrained")
    ax.set(xlim=(-.92, 12.68), ylim=(-3.65, 1.3))
    ax.axis("off")
    for wire in range(N_QUBITS):
        ax.hlines(-wire, -.2, 12.48, color=GRAY, linewidth=.85, zorder=0)
        ax.text(-.38, -wire, rf"$q_{{{wire}}}$", ha="right", va="center", fontsize=9)
    for left, right, label in [(0, .9, "Encoding"), (1.1, 5.9, "Layer 1"),
                               (6.1, 10.9, "Layer 2"), (11.15, 12.47, "Readout")]:
        ax.hlines(.63, left, right, color=GRAY, linewidth=.65)
        ax.text((left+right)/2, .75, label, ha="center", va="bottom", fontsize=8.5)
    for position, op in enumerate(tape.operations):
        if op.name == "RY":
            token = int(op.parameters[0])
            if token <= N_QUBITS:
                column, label, fill = .45, rf"$R_Y(x_{{{token-1}}})$", "#E5F4F0"
            else:
                idx = token - 1 - N_QUBITS
                column, label, fill = 1.55 + 5*(idx//N_QUBITS), rf"$R_Y(\theta_{{{idx}}})$", "#EAF2FC"
            y = -op.wires[0]
            ax.add_patch(Rectangle((column-.40, y-.24), .80, .48, facecolor=fill, edgecolor=GRAY, lw=.8))
            ax.text(column, y, label, ha="center", va="center", fontsize=8.5)
        else:
            # A ring's four ordered CNOTs occupy the next four columns.
            pos = position - N_QUBITS
            layer, offset = divmod(pos, N_QUBITS + len(manifest["ring"]))
            column = 2.52 + 5*layer + offset-N_QUBITS
            control, target = (-wire for wire in op.wires)
            ax.vlines(column, control, target, color=INK, lw=.9, zorder=1)
            ax.plot(column, control, "o", ms=4.3, color=INK)
            ax.add_patch(Circle((column, target), .13, facecolor="white", edgecolor=INK, lw=.9, zorder=2))
            ax.plot([column-.1, column+.1], [target, target], color=INK, lw=.8)
            ax.plot([column, column], [target-.1, target+.1], color=INK, lw=.8)
    ax.add_patch(Rectangle((11.52, -READOUT-.24), .8, .48, facecolor="#F0F3F7", edgecolor=GRAY, lw=.8))
    ax.text(11.92, -READOUT, r"$Z$", ha="center", va="center", fontsize=9)
    return fig


def class_distribution(data):
    fig, ax = plt.subplots(figsize=(COL, 2.1), layout="constrained")
    rows = data["hospitals"]
    sites = [f"Hospital {row['hospital']}" for row in rows]
    cumulative = np.zeros(len(rows))
    for label, color in [("benign", "#526D86"), ("malignant", "#A84F24")]:
        counts = np.array([row[label] for row in rows])
        ax.barh(sites, counts, left=cumulative, color=color, height=.53, label=label.title())
        cumulative += counts
    for y, total in enumerate(cumulative):
        ax.text(total + 4, y, f"{total:.0f}", va="center")
    ax.invert_yaxis()
    ax.set(xlim=(0, max(cumulative)*1.16), xlabel="Training examples")
    ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax.grid(axis="x")
    fig.legend(loc="outside lower center", ncols=2)
    return fig


def training_loss(data):
    fig, ax = plt.subplots(figsize=(COL, 2.55), layout="constrained")
    x = np.arange(1, data["rounds"]+1)
    size = len(data["seeds"])
    bootstrap = np.random.default_rng(BOOTSTRAP_SEED).integers(size, size=(BOOTSTRAP_REPLICATES, size))
    for method in METHODS:
        label, color, style = STYLE[method]
        values = np.asarray([data["loss"][method][str(seed)] for seed in data["seeds"]])
        lo, hi = np.quantile(values[bootstrap].mean(axis=1), [.025, .975], axis=0)
        ax.fill_between(x, lo, hi, color=color, alpha=.12, linewidth=0)
        ax.plot(x, values.mean(axis=0), label=label, color=color, linestyle=style, lw=1.3)
    ax.set(xlim=(1, data["rounds"]), ylim=(0, None), xlabel="Round (before update)",
           ylabel="Weighted batch loss")
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.grid(axis="y")
    fig.legend(loc="outside lower center", ncols=2)
    return fig


def validation(data):
    dev = data["validation"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.58), sharey=True, layout="constrained")
    for ax, metric, title in zip(axes, METRICS, ("Average precision", "Macro-F1", "Malignant recall"), strict=True):
        for method, (label, color, style) in STYLE.items():
            values = np.asarray([dev["metrics"][method][str(seed)][metric] for seed in dev["seeds"]])
            ax.fill_between(range(dev["rounds"]+1), values.min(axis=0), values.max(axis=0),
                            color=color, alpha=.05, linewidth=0)
            ax.plot(range(dev["rounds"]+1), values.mean(axis=0), label=label,
                    color=color, linestyle=style, lw=1.35)
        ax.set(title=title, xlim=(0, dev["rounds"]), ylim=(0, 1),
               xticks=[0, 10, 20, 30], yticks=np.linspace(0, 1, 6), xlabel="Completed updates")
        ax.grid(axis="y")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=5,
               columnspacing=1.1, handlelength=2.4)
    return fig


def budget(data):
    fig, ax = plt.subplots(figsize=(COL, 2.29), layout="constrained")
    cumulative = np.zeros(len(METHODS))
    stages = ("Training forward", "Validation proxy", "Pilot", "Production")
    fills = ("#8296AB", "#987CB4", "#DBA656", "#377E8A")
    for stage, label, fill in zip(STAGES, stages, fills, strict=True):
        shots = np.asarray([data["budget"][method][stage] for method in METHODS])
        bars = ax.barh(range(len(METHODS)), shots, left=cumulative, height=.57,
                       color=fill, edgecolor="white", linewidth=.5, label=label)
        if stage in ("validation_direction", "pilot"):
            bars[1].set_hatch("////")
        cumulative += shots
    ax.set(xlabel="Measured shots per round", xlim=(0, max(cumulative)*1.024),
           xticks=[0, 500, 1000, 1500, 2000], yticks=range(len(METHODS)),
           yticklabels=[STYLE[m][0] for m in METHODS])
    for tick, method in zip(ax.get_yticklabels(), METHODS, strict=True):
        tick.set_color(STYLE[method][1])
    ax.invert_yaxis()
    ax.grid(axis="x")
    fig.legend(loc="outside lower center", ncols=2)
    return fig


def directional_variance(data):
    fig, ax = plt.subplots(figsize=(COL, 2.04), layout="constrained")
    references = METHODS[1:]
    labels = []
    handles = []
    ax.axvline(0, color=INK, lw=.9, ls="--", zorder=1)
    for i, method in enumerate(references):
        summary = data["directional"][method]
        labels.append(f"{STYLE[method][0]}\n{summary['direction_increases']}/{summary['defined_pairs']} increases")
        for (seed, row), marker, offset in zip(sorted(summary["by_seed"].items()), ("o", "s", "^"),
                                                (-.14, 0, .14), strict=True):
            ax.scatter(row["mean_directional_change"]*1e3, i+offset, marker=marker, s=30,
                       color=STYLE[method][1], edgecolor="white", linewidth=.5, zorder=3)
            if i == 0:
                handles.append(Line2D([], [], marker=marker, color=GRAY, linestyle="None", label=f"Seed {seed}"))
    ax.set(yticks=[0, 1], yticklabels=labels, ylim=(1.55, -.55),
           xlabel=r"Guarded $-$ reference variance ($10^{-3}$)")
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.grid(axis="x")
    fig.legend(handles=handles, loc="outside lower center", ncols=3, columnspacing=.8)
    return fig


def shot_allocation(data):
    matrices = data["allocation"]["shots"]
    vmin = min(np.min(matrices[m]) for m in METHODS)
    vmax = max(np.max(matrices[m]) for m in METHODS)
    fig, axes = plt.subplots(3, 1, figsize=(COL, 3.56), sharex=True, layout="constrained")
    for ax, method in zip(axes, METHODS, strict=True):
        values = np.array(matrices[method])
        rows, cols = values.shape
        mesh = ax.pcolormesh(values, cmap="cividis", vmin=vmin, vmax=vmax,
                             edgecolors="white", linewidths=.35)
        for (i, j), count in np.ndenumerate(values):
            fg = "white" if mesh.norm(count) < .46 else "#111111"
            ax.text(j+.5, i+.5, str(count), color=fg, ha="center", va="center", fontsize=7.5)
        ax.set(title=f"{STYLE[method][0]} ({values.sum():,} shots)", yticks=np.arange(rows)+.5,
               yticklabels=np.arange(1, rows+1), ylim=(rows, 0))
        ax.title.set_color(STYLE[method][1])
        ax.tick_params(length=0)
    axes[-1].set(xticks=np.arange(cols)+.5, xticklabels=range(cols), xlabel=r"Parameter index $j$")
    fig.supylabel("Hospital", fontsize=8.5)
    colorbar = fig.colorbar(mesh, ax=axes, shrink=.84, pad=.025)
    colorbar.set_label("Production shots", fontsize=8)
    colorbar.solids.set_rasterized(False)
    return fig


def confusion(data):
    counts = data["confusion"]["counts"]
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.5), sharey=True)
    fig.subplots_adjust(left=.116, right=.90, bottom=.225, top=.89, wspace=.09)
    color_axis = fig.add_axes((.916, .265, .014, .56))
    for ax, method in zip(axes, METHODS, strict=True):
        total = np.asarray(list(counts[method].values())).sum(axis=0)
        average = total / len(data["confusion"]["seeds"])
        percentage = 100 * total / total.sum(axis=1, keepdims=True)
        mesh = ax.pcolormesh(percentage, cmap="Blues", vmin=0, vmax=100,
                             edgecolors="white", linewidths=.7)
        for (i, j), pct in np.ndenumerate(percentage):
            ax.text(j+.5, i+.5, f"{pct:.1f}%\n({average[i, j]:.1f})",
                    color="white" if pct >= 62 else INK, ha="center", va="center", fontsize=8)
        ax.set(title=STYLE[method][0], aspect="equal", ylim=(2, 0),
               xticks=[.5, 1.5], yticks=[.5, 1.5], xticklabels=["Benign", "Malignant"],
               yticklabels=["Benign", "Malignant"])
        ax.title.set_color(STYLE[method][1])
        ax.tick_params(length=0)
    axes[0].set_ylabel("True class")
    fig.supxlabel("Predicted class", fontsize=8.5, x=.508, y=.04)
    colorbar = fig.colorbar(mesh, cax=color_axis, label="Share of true class (%)", ticks=[0, 50, 100])
    colorbar.solids.set_rasterized(False)
    return fig


PLOTS = {
    "architecture": architecture, "pennylane-circuit": circuit,
    "hospital-class-distribution": class_distribution, "training-batch-loss": training_loss,
    "development-validation": validation, "measurement-budget": budget,
    "protected-directional-variance": directional_variance, "shot-allocation": shot_allocation,
    "holdout-confusion": confusion,
}


def export(folder, data):
    folder.mkdir()
    for name, plot in PLOTS.items():
        fig = plot(data)
        fig.savefig(folder / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(folder / f"{name}.png", dpi=PNG_DPI)
        plt.close(fig)
