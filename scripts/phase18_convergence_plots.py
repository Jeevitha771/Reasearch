"""Full-scale and paired views of the recorded Phase 18 trajectories."""

from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from .phase18_plots import (
    BOOTSTRAP_REPLICATES, BOOTSTRAP_SEED, COL, GRAY, INK, PNG_DPI, STYLE, WIDE, plt,
)


METRIC_TITLES = {"training_loss": "Training-batch loss", "average_precision": "Average precision",
                 "macro_f1": "Macro-F1", "malignant_recall": "Malignant recall"}
MARKERS = dict(zip(STYLE, ("o", "s", "^", "D", "v"), strict=True))
GUARD = "guarded_box"


def seed_bootstrap(values):
    """Pointwise percentiles of means resampled along the seed axis only."""
    n = values.shape[0]
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(BOOTSTRAP_REPLICATES, n))
    return np.quantile(values[indices].mean(axis=1), [.025, .975], axis=0)


def zoom_window(rounds, series, width):
    """Pick a local window with large method spread relative to its vertical range."""
    means = np.stack([values.mean(axis=0) for values in series.values()])
    scores = []
    for index in range(len(rounds)-width+1):
        window = means[:, index:index+width]
        spread = np.ptp(window, axis=0).mean()
        scores.append(spread / max(np.ptp(window), 1e-12))
    start = int(np.argmax(scores))
    return [int(rounds[start]), int(rounds[start+width-1])]


def plot_means(ax, rounds, series, marker_step):
    for method, values in series.items():
        _, color, style = STYLE[method]
        ax.plot(rounds, values.mean(axis=0), color=color, ls=style, lw=1.1, zorder=2)
    # Markers occupy different recorded rounds. The common x positions of the lines are unchanged.
    for i, (method, values) in enumerate(series.items()):
        ax.plot(rounds, values.mean(axis=0), color=STYLE[method][1], ls="none", marker=MARKERS[method],
                markevery=(i % marker_step, marker_step), ms=3.3, mfc="white", mew=.85, zorder=3)


def handles(methods):
    return [Line2D([], [], label=STYLE[m][0], color=STYLE[m][1], ls=STYLE[m][2], lw=1.1,
                   marker=MARKERS[m], ms=4, mfc="white", mew=.85) for m in methods]


def inset(ax, bounds, rounds, series, window):
    lo, hi = window
    inside = (rounds >= lo) & (rounds <= hi)
    local = {method: v[:, inside] for method, v in series.items()}
    envelope = np.stack([v.mean(axis=0) for v in local.values()])
    pad = max(np.ptp(envelope)*.12, .0005)
    ax.axvspan(lo, hi, color="#D5E0EC", alpha=.36, lw=0, zorder=0)
    zoom = ax.inset_axes(bounds, zorder=5)
    plot_means(zoom, rounds[inside], local, marker_step=3)
    zoom.set(xlim=(lo-.18, hi+.18), ylim=(envelope.min()-pad, envelope.max()+pad),
             xticks=[lo, (lo+hi)//2, hi])
    zoom.set_title("Zoom", loc="left", fontsize=7, pad=2, fontweight="normal")
    zoom.yaxis.set_major_locator(MaxNLocator(nbins=2))
    zoom.tick_params(labelsize=6.5, length=2, pad=1.5)
    zoom.grid(axis="y", alpha=.55)
    for spine in zoom.spines.values():
        spine.set_visible(True)
        spine.set_color(GRAY)
        spine.set_linewidth(.5)


def loss_full(rounds, series, window, limits):
    fig, ax = plt.subplots(figsize=(COL, 2.73), layout="constrained")
    for method, values in series.items():
        lower, upper = seed_bootstrap(values)
        ax.fill_between(rounds, lower, upper, color=STYLE[method][1], alpha=.10, linewidth=0)
    plot_means(ax, rounds, series, marker_step=5)
    ax.set(xlim=(rounds[0], rounds[-1]), ylim=limits, xlabel="Round (before update)",
           ylabel="Weighted batch loss", xticks=[1, 5, 10, 15, 20, 25, 30])
    ax.grid(axis="y")
    inset(ax, (.52, .64, .45, .27), rounds, series, window)
    fig.legend(handles=handles(series), loc="outside lower center", ncols=2)
    return fig


def validation_full(rounds, metrics, windows):
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.92), sharey=True, layout="constrained")
    for ax, (metric, series) in zip(axes, metrics.items(), strict=True):
        for method, values in series.items():
            ax.fill_between(rounds, values.min(axis=0), values.max(axis=0), color=STYLE[method][1],
                            alpha=.053, linewidth=0)
        plot_means(ax, rounds, series, marker_step=6)
        ax.set(title=METRIC_TITLES[metric], xlim=(rounds[0], rounds[-1]), ylim=(0, 1),
               xticks=[0, 10, 20, 30], yticks=np.linspace(0, 1, 6), xlabel="Completed updates")
        ax.grid(axis="y")
        inset(ax, (.38, .15, .58, .34), rounds, series, windows[metric])
    fig.legend(handles=handles(next(iter(metrics.values()))), loc="outside lower center", ncols=5,
               columnspacing=1, handlelength=2.2)
    return fig


def plot_difference(ax, rounds, contrast, method):
    color = STYLE[method][1]
    ax.fill_between(rounds, contrast["lower"], contrast["upper"], color=color, alpha=.20, linewidth=0)
    ax.axhline(0, color=INK, ls=(0, (3, 2)), lw=.75, zorder=2)
    ax.plot(rounds, contrast["mean"], color=color, linestyle=STYLE[method][2], lw=1.15, zorder=3,
            marker=MARKERS[method], ms=3, mfc="white", mew=.8, markevery=5)
    ax.set_xlim(rounds[0], rounds[-1])
    ax.grid(axis="y")


def symmetric_limits(contrasts):
    limit = max(np.max(np.abs([stats["lower"], stats["upper"]])) for stats in contrasts.values())
    return (-1.09 * limit, 1.09 * limit) if limit else (-.01, .01)


def loss_paired(rounds, contrasts):
    fig, axes = plt.subplots(2, 1, figsize=(COL, 3.25), sharex=True, sharey=True, layout="constrained")
    limits = symmetric_limits(contrasts)
    for ax, (method, stats) in zip(axes, contrasts.items(), strict=True):
        plot_difference(ax, rounds, stats, method)
        ax.set(title=STYLE[method][0], ylim=limits)
        ax.title.set_color(STYLE[method][1])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
    axes[-1].set(xlabel="Round (before update)", xticks=[1, 5, 10, 15, 20, 25, 30])
    fig.supylabel("Guarded − baseline loss", fontsize=8.5)
    return fig


def validation_paired(rounds, metrics):
    fig, axes = plt.subplots(3, 4, figsize=(WIDE, 4.65), sharex=True, sharey="row", layout="constrained")
    for i, (metric, contrasts) in enumerate(metrics.items()):
        for j, (method, stats) in enumerate(contrasts.items()):
            ax = axes[i, j]
            plot_difference(ax, rounds, stats, method)
            ax.set(ylim=symmetric_limits(contrasts), xticks=[0, 10, 20, 30])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
            if i == 0:
                ax.set_title(STYLE[method][0], color=STYLE[method][1], fontsize=8)
            if j == 0:
                label = "AP" if metric == "average_precision" else METRIC_TITLES[metric]
                ax.set_ylabel(f"{label} (pp)")
    fig.supxlabel("Completed updates", fontsize=8.5)
    return fig


def save(figure, folder, name):
    figure.savefig(folder / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    figure.savefig(folder / f"{name}.png", dpi=PNG_DPI)
    plt.close(figure)
