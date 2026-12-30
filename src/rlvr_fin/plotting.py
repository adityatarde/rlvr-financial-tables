"""One figure style for the whole project.

Colors are the first slots of a colorblind-validated categorical palette, used
in a fixed order so a series keeps its color across figures. Thin lines, a light
grid, no top or right spines, text in neutral inks rather than series colors.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def setup() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "semibold",
        "axes.titlelocation": "left", "axes.labelcolor": TEXT_2, "axes.edgecolor": "#bbbbbb",
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "lines.linewidth": 2, "lines.markersize": 7,
        "legend.frameon": False,
    })


def save(fig, path_stem) -> None:
    fig.savefig(f"{path_stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{path_stem}.svg", bbox_inches="tight")
    plt.close(fig)
