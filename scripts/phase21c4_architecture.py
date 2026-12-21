"""Render the verified WDBC simulation data flow (no dataset access)."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_architecture(directory):
    fig, ax = plt.subplots(figsize=(7.16, 3.65))
    ax.set(xlim=(0, 10), ylim=(0, 5))
    ax.axis("off")

    def box(x, y, w, h, label, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03",
                                    facecolor=color, edgecolor="#36536a", linewidth=0.9))
        ax.text(x+w/2, y+h/2, label, ha="center", va="center", fontsize=8)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10,
                                    color="#36536a", linewidth=0.9))

    box(0.15, 2.05, 1.45, 0.85, "WDBC\n569 rows", "#e3edf5")
    box(2.15, 2.05, 1.5, 0.85, "Stratified\nsplit", "#e3edf5")
    arrow((1.6, 2.48), (2.15, 2.48))
    box(4.25, 3.85, 1.7, 0.8, "Train: 398\nfit scaler/PCA", "#d9ead3")
    box(4.25, 2.05, 1.7, 0.85, "Development: 85\n60 eval / 25 proxy", "#fff0cc")
    box(4.25, 0.3, 1.7, 0.8, "Locked: 86\nexcluded here", "#eeeeee")
    for y in (4.25, 2.48, 0.7):
        arrow((3.65, 2.48), (4.25, y))
    box(6.55, 3.85, 1.45, 0.8, "3 clients\n1 row each", "#d9ead3")
    box(8.55, 3.85, 1.3, 0.8, "Forward +\nproduction", "#d9ead3")
    box(6.55, 2.05, 1.45, 0.85, "Proxy\ndirection", "#fff0cc")
    box(6.55, 0.35, 1.45, 0.8, "Train-batch\n8-shot pilots", "#d9ead3")
    box(8.55, 2.05, 1.3, 0.85, "Guard /\nschedule", "#e3edf5")
    arrow((5.95, 4.25), (6.55, 4.25))
    arrow((8.0, 4.25), (8.55, 4.25))
    arrow((5.95, 2.48), (6.55, 2.48))
    arrow((8.0, 2.48), (8.55, 2.48))
    arrow((8.0, 0.75), (9.2, 2.05))
    arrow((9.2, 2.9), (9.2, 3.85))
    ax.text(9.05, 0.35, "All shots charged", ha="center", va="center",
            fontsize=7, color="#36536a")
    fig.savefig(directory / "architecture.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(directory / "architecture.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
