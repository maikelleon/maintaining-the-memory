"""
Draw the two conceptual schematics (threat model, architecture) as clean
matplotlib diagrams. Figure 1 (threat) uses large boxes with all text set
inside them. Figure 2 (architecture) separates the read path (left) from the
write/maintenance path (right) so the flow is easy to follow. Saves PDFs
into ../figures/, in the same font as the data figures.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10})

BLUE = "#cfe3f3"; GREY = "#e8e8e8"; RED = "#f6cccc"; GREEN = "#cdebd8"
EDGE = "#333333"; BLUEEDGE = "#1f6fb2"; REDEDGE = "#b22222"; GREENEDGE = "#2e7d32"


def box(ax, xy, w, h, text, fc=GREY, fs=10, lw=1.3, ec=EDGE, weight="normal"):
    x, y = xy
    p = FancyBboxPatch((x - w/2, y - h/2), w, h,
                       boxstyle="round,pad=0.015,rounding_size=0.10",
                       fc=fc, ec=ec, lw=lw, zorder=2)
    ax.add_patch(p)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs,
            zorder=3, weight=weight)
    return (x, y, w, h)


def arrow(ax, p0, p1, color=EDGE, ls="-", rad=0.0, lw=1.6):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=15,
                        lw=lw, color=color, ls=ls,
                        connectionstyle=f"arc3,rad={rad}", zorder=1,
                        shrinkA=2, shrinkB=2)
    ax.add_patch(a)


def label(ax, xy, text, color=EDGE, fs=9, bg="white"):
    ax.text(xy[0], xy[1], text, ha="center", va="center", fontsize=fs,
            color=color, zorder=5,
            bbox=dict(boxstyle="round,pad=0.15", fc=bg, ec="none", alpha=0.9))


# =====================================================================
# Figure 1 - threat model
# =====================================================================
fig, ax = plt.subplots(figsize=(7.4, 4.0))
ax.set_xlim(0, 12); ax.set_ylim(0, 6.0); ax.axis("off")

box(ax, (1.85, 3.15), 2.9, 1.5, "LLM\nagent", fc=BLUE, fs=12)
box(ax, (6.0, 3.15), 3.2, 1.7, "Maintenance layer\n(gated Retain step)",
    fc=GREEN, fs=10.5, lw=1.8, ec=GREENEDGE, weight="bold")
box(ax, (10.15, 3.15), 2.9, 1.5, "Memory\n(case base)", fc=GREY, fs=11)
box(ax, (6.0, 5.15), 3.6, 1.0, "Attacker / shared writes", fc=RED, fs=10.5, ec=REDEDGE)

# benign write path (left to right) through the gate
arrow(ax, (3.30, 3.45), (4.40, 3.45))
label(ax, (3.85, 3.78), "experience\n(Retain)")
arrow(ax, (7.60, 3.45), (8.70, 3.45))
label(ax, (8.15, 3.78), "admit /\nprune")
# retrieval path back, routed clearly BELOW the boxes
arrow(ax, (9.30, 1.95), (2.90, 1.95), color=BLUEEDGE)
label(ax, (6.0, 1.72), "retrieve  (Reuse)", color=BLUEEDGE)
# adversarial injection into the write stream
arrow(ax, (6.0, 4.65), (6.0, 4.05), color=REDEDGE, ls="--")
label(ax, (7.15, 4.35), "poisoned cases", color=REDEDGE)

ax.text(6.0, 0.55,
        "The maintenance layer is the only point on the write-back path "
        "that inspects a case before it is retained.",
        ha="center", va="center", fontsize=8.8, style="italic")
fig.savefig(os.path.join(OUT, "fig_threat.pdf"), bbox_inches="tight")
plt.close(fig)


# =====================================================================
# Figure 2 - architecture: read path left, write/maintenance path right
# =====================================================================
fig, ax = plt.subplots(figsize=(7.6, 5.0))
ax.set_xlim(0, 12); ax.set_ylim(0, 7.6); ax.axis("off")

cy = 6.1
box(ax, (2.0, cy), 2.2, 1.0, "Retrieve", fc=BLUE, fs=11)
box(ax, (4.7, cy), 2.2, 1.0, "Reuse", fc=GREY, fs=11)
box(ax, (7.4, cy), 2.2, 1.0, "Revise", fc=GREY, fs=11)
box(ax, (10.0, cy), 2.2, 1.0, "Retain", fc=BLUE, fs=11)

arrow(ax, (3.10, cy), (3.60, cy))
arrow(ax, (5.80, cy), (6.30, cy))
arrow(ax, (8.50, cy), (8.90, cy))
arrow(ax, (10.0, 6.62), (2.0, 6.62), rad=0.30)
label(ax, (6.0, 7.35), "agent cycle")

box(ax, (5.6, 1.2), 2.6, 1.0, "Memory\n(case base)", fc=GREY, fs=10.5)
box(ax, (9.1, 3.3), 2.8, 1.2, "Maintenance\nlayer",
    fc=GREEN, fs=10.5, lw=1.9, ec=GREENEDGE, weight="bold")

arrow(ax, (10.0, 5.55), (9.1, 3.95), color=REDEDGE)
label(ax, (10.6, 4.7), "write-back\n(Retain)", color=REDEDGE)
arrow(ax, (8.55, 2.85), (6.55, 1.65), color=GREENEDGE)
label(ax, (8.2, 2.0), "admit /\nprune", color=GREENEDGE)
arrow(ax, (4.55, 1.55), (2.2, 5.55), color=BLUEEDGE, rad=0.12)
label(ax, (2.5, 3.5), "retrieve\n(Reuse)", color=BLUEEDGE)
ax.text(9.1, 4.3, "the contribution", ha="center", va="center",
        fontsize=8.3, style="italic", color=GREENEDGE)

ax.text(6.0, 0.15,
        "Retrieve and Reuse are mature; the contribution gates the Retain "
        "write-back through the maintenance layer.",
        ha="center", va="center", fontsize=8.8, style="italic")
fig.savefig(os.path.join(OUT, "fig_arch.pdf"), bbox_inches="tight")
plt.close(fig)

print("schematics written: fig_threat, fig_arch")
