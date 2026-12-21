"""Data flow for Phase 21C5, with pre-production measurements shown explicitly."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_architecture(directory):
    fig, ax = plt.subplots(figsize=(7.16, 3.8))
    ax.set(xlim=(0, 10), ylim=(0, 5.4))
    ax.axis("off")
    def box(x, y, w, h, label, color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.03",
                     facecolor=color,edgecolor="#36536a",linewidth=.9))
        ax.text(x+w/2,y+h/2,label,ha="center",va="center",fontsize=8)
    def arrow(a,b):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=10,
                     color="#36536a",linewidth=.9,shrinkA=0,shrinkB=0))
    blue, green, gold, gray = "#e3edf5", "#d9ead3", "#fff0cc", "#eeeeee"
    box(.1,2.25,1.25,.8,"WDBC\n569 rows",blue)
    box(1.75,2.25,1.4,.8,"Stratified\nsplit",blue)
    arrow((1.35,2.65),(1.75,2.65))
    box(3.65,4.3,1.55,.8,"Train: 398\nfit scaler/PCA",green)
    box(3.65,2.25,1.55,.8,"Dev: 85\n60 eval / 25 proxy",gold)
    box(3.65,.35,1.55,.8,"Locked: 86\nexcluded here",gray)
    for y in (4.7,2.65,.75): arrow((3.15,2.65),(3.65,y))
    box(5.7,4.3,1.65,.8,"3 clients\n1 row each",green)
    arrow((5.2,4.7),(5.7,4.7))
    box(7.85,4.3,2.0,.8,"Train-forward\nresiduals",green)
    arrow((7.35,4.7),(7.85,4.7))
    box(5.7,2.25,1.65,.8,"Proxy direction",gold)
    arrow((5.2,2.65),(5.7,2.65))
    box(5.7,.35,1.65,.8,"Train-batch\n8-shot pilots",green)
    arrow((6.15,4.3),(6.15,3.85))
    ax.plot([6.15,5.45,5.45],[3.85,3.85,.75],color="#36536a",lw=.9)
    arrow((5.45,.75),(5.7,.75))
    box(7.85,2.25,2,.8,"Guard / schedule",blue)
    arrow((8.85,4.3),(8.85,3.05))
    arrow((7.35,2.65),(7.85,2.65))
    arrow((7.35,.75),(8.35,2.25))
    box(7.85,.35,2,.8,"Fresh production",green)
    arrow((8.85,2.25),(8.85,1.15))
    fig.savefig(directory/"architecture.pdf",bbox_inches="tight",pad_inches=.04)
    fig.savefig(directory/"architecture.png",dpi=300,bbox_inches="tight",pad_inches=.04)
    plt.close(fig)
