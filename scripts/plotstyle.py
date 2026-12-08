"""Shared matplotlib look for the report figures.

Colours: categorical slots 1-6 and the blue ordinal ramp from the dataviz reference
palette. Both sets were checked with its colour-vision validator. Slots 2-5 are below
3:1 contrast on white, so plots using them carry direct labels or printed values.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# blue, orange, aqua, yellow, magenta, green: passes the adjacent-pair checks in this order
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
PAYLOAD_RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # light to dark = light to heavy
INK, INK_SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelcolor": INK_SOFT,
    "axes.edgecolor": AXIS,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK_SOFT,
    "ytick.color": INK_SOFT,
    "text.color": INK,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "lines.linewidth": 1.6,
})


def label_line_end(ax, x, y, text, color, dx=4):
    """Write the series name right after the last point of a line."""
    ax.annotate(text, (x[-1], y[-1]), xytext=(dx, 0), textcoords="offset points",
                va="center", fontsize=8, color=INK, fontweight="bold")
    ax.plot(x[-1], y[-1], "o", color=color, ms=3)
