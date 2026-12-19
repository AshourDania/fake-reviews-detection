import matplotlib as mpl

REAL = "#257de0"   # OR - original / human written
FAKE = "#f47230"   # CG - computer generated
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def apply():
    mpl.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    })
