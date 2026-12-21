"""Print-scale plates for the final Phase 18 manuscript."""

from matplotlib.ticker import MaxNLocator
import numpy as np

from .phase18_convergence_plots import MARKERS, handles, validation_paired
from .phase18_plots import COL, INK, STYLE, WIDE, plt


def validation_print(data):
    keys = ("average_precision", "macro_f1", "malignant_recall")
    curves = {k: {method: data["contrasts"][k][method] for method in STYLE if method != "guarded_box"}
              for k in keys}
    with plt.rc_context({"axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5}):
        fig = validation_paired(data["rounds"]["validation"], curves)
    fig.set_size_inches(WIDE, 4.62)
    for ax in fig.axes[:4]:
        ax.title.set_fontsize(9)
    fig.axes[8].set_ylabel("Malig. recall (pp)")
    fig.supxlabel("Completed updates", fontsize=9)
    return fig


def heldout_ap(data):
    data = {method: data[method] for method in STYLE if method in data}
    fig, (ax, summary) = plt.subplots(1, 2, figsize=(WIDE, 1.91), sharey=True,
                                      width_ratios=[4.6, 2.1], layout="constrained")
    seeds = sorted(next(iter(data.values()))["seed_differences_pp"], key=int)
    for j, (name, row) in enumerate(data.items()):
        _, color, _ = STYLE[name]
        marker = MARKERS[name]
        values = [row["seed_differences_pp"][seed] for seed in seeds]
        ax.scatter(range(len(seeds)), values, marker=marker, s=25, facecolor="white", edgecolor=color,
                   linewidth=1.05, zorder=3)
        summary.vlines(j, *row["interval_pp"], color=color, lw=1.35, zorder=3)
        summary.hlines(row["interval_pp"], j-.07, j+.07, color=color, lw=1.1, zorder=3)
        summary.scatter(j, row["mean_pp"], marker=marker, s=34, facecolor="white", edgecolor=color,
                        linewidth=1.2, zorder=4)
    for panel in (ax, summary):
        panel.axhline(0, color=INK, linewidth=.8, linestyle="--")
        panel.grid(axis="y")
    ax.set(title="Paired seed differences", xlabel="Training seed", xticks=range(len(seeds)), xticklabels=seeds,
           ylabel="AP difference (pp)")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    summary.set(title="Mean and 95% interval", xlim=(-.5, len(data)-.5),
                xticks=range(len(data)), xticklabels=["Matched", "Practical"])
    markers = handles(data)
    for handle in markers:
        handle.set_linestyle("none")
    fig.legend(handles=markers, loc="outside lower center", ncols=2)
    return fig


def allocation_plate(matrices, vmin, vmax, *, aggregate):
    fig, axes = plt.subplots(3, 1, figsize=(COL, 2.83), sharex=True, layout="constrained")
    for ax, (method, values) in zip(axes, matrices.items(), strict=True):
        values = np.asarray(values)
        sites, angles = values.shape
        mesh = ax.pcolormesh(values, cmap="cividis", vmin=vmin, vmax=vmax,
                             edgecolors="white", linewidths=.3, zorder=1)
        for (site, angle), count in np.ndenumerate(values):
            fg = "white" if mesh.norm(count) < .45 else "#111111"
            label = f"{count:.1f}" if aggregate else str(int(count))
            ax.text(angle+.5, site+.5, label, ha="center", va="center", fontsize=7.3, color=fg)
        ax.set(title=STYLE[method][0], yticks=np.arange(sites)+.5, yticklabels=np.arange(1, sites+1),
               ylim=(sites, 0))
        ax.title.set_color(STYLE[method][1])
        ax.tick_params(length=0)
    axes[-1].set(xticks=np.arange(angles)+.5, xticklabels=range(angles), xlabel=r"Parameter index $j$")
    fig.supylabel("Hospital", fontsize=8.5)
    scale = fig.colorbar(mesh, ax=axes, shrink=.84, pad=.023)
    scale.set_label("Production shots", fontsize=8)
    scale.solids.set_rasterized(False)
    scale.solids.set_edgecolor("face")
    return fig
