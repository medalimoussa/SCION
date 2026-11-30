"""Figure style (IEEE two-column sizes) and colours.

Colour follows the model in every figure, and line style or marker repeats the information for grayscale print:
  blue #2a78d6 S2 only, orange #eb6834 SCION, green #1baf7a early fusion, gray #8f8e88 shuffled-S1 control.
The three hues stay distinguishable under the common colour-vision deficiencies.
"""

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

COL_W = 3.49  # in, IEEE column width
TXT_W = 7.16  # in, IEEE text width
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dcdbd7"
C_S2, C_S1, C_EARLY, C_SHUF = "#2a78d6", "#eb6834", "#1baf7a", "#8f8e88"


def setup():
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8, "legend.fontsize": 7.6,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "lines.linewidth": 1.1,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.4, "axes.axisbelow": True,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.015,
        "hatch.linewidth": 0.5,
    })


def cmap_height():
    """Green ramp, light (low) to dark (tall)."""
    return LinearSegmentedColormap.from_list("height", ["#f2f6e9", "#bcdc9e", "#7cbf6a", "#3f9447", "#1b6630",
                                                       "#0b3d1c"])


def cmap_diverging():
    """|e_S2| - |e_SCION|: red where SCION is worse, gray at 0, blue where it is better."""
    return LinearSegmentedColormap.from_list("div", ["#b8302f", "#ef8e8d", "#f0efec", "#6da7ec", "#1c5cab"])
