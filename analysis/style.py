"""House style of the figures (paper and slides).

Follows the QuantMinds / energy-shocks decks: Open Sans text, Computer Modern
maths, navy / red / grey palette, thin recessive axes, direct labels. Figures are
sized in centimetres for the 16 x 9 cm beamer page (full content width 14.16 cm)
and are vector PDFs, so the paper can include them at any width.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / "slides" / "fonts"

CM = 1 / 2.54
WIDTH = 14.16 * CM          # content width of a slide
HALF = 6.9 * CM             # one column of a two-column slide

# Palette (sampled from the decks).
NAVY, RED, GREY, TEXT = "#204376", "#C8372D", "#7A808A", "#111111"
MID, LIGHT, PALE = "#6F8DB8", "#9CB0CF", "#D5DCE8"
GREEN = "#2E9E6E"
LAND, BORDER = "#F1F2F4", "#FFFFFF"
GRID = "#E6E8EC"

# Fixed colour per entity, never by rank.
SCENARIO_COLOUR = {"present": GREY, "ssp126": MID, "ssp585": RED}
SCENARIO_LABEL = {"present": "Present climate", "ssp126": "SSP1-2.6", "ssp585": "SSP5-8.5"}
PROTECTION_LABEL = {5: "Low (5-yr)", 25: "Medium (25-yr)", 100: "High (100-yr)"}
STRATEGY_COLOUR = {"random": GREY, "highest_exposure": MID, "highest_degree": NAVY, "own_loss": RED,
                   "systemic_loss": GREEN}
STRATEGY_LABEL = {"random": "Random", "highest_exposure": "Highest exposure first",
                  "highest_degree": "Highest degree first", "own_loss": "Highest expected own loss first",
                  "systemic_loss": "Highest loss avoided (spillovers included) first"}
ASSET_COLOUR = {"power": NAVY, "mine": TEXT, "terminal": RED}
ASSET_LABEL = {"power": "Power plant", "mine": "Coal mine", "terminal": "Coal terminal"}
DIRECT_COLOUR, SUPPLY_CHAIN_COLOUR = LIGHT, NAVY


def setup() -> None:
    for f in FONTS.glob("OpenSans-*.ttf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({
        "font.family": "Open Sans", "font.size": 5.6, "mathtext.fontset": "cm", "pdf.fonttype": 42,
        "axes.linewidth": 0.5, "axes.edgecolor": GREY, "axes.labelcolor": GREY, "axes.labelsize": 5.6,
        "axes.titlesize": 6.2, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 4,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": GREY, "ytick.color": GREY, "xtick.labelsize": 5.2, "ytick.labelsize": 5.2,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.0, "ytick.major.size": 2.0,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.4,
        "legend.frameon": False, "legend.fontsize": 5.2, "legend.handlelength": 1.4,
        "lines.linewidth": 1.0, "savefig.dpi": 300, "figure.dpi": 150,
    })


def ygrid(ax) -> None:
    ax.yaxis.grid(True, color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)


def xgrid(ax) -> None:
    ax.xaxis.grid(True, color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)


def label(ax, x, y, text, colour=TEXT, **kw) -> None:
    """Direct label in text ink (identity is carried by the adjacent mark)."""
    kw.setdefault("fontsize", 5.2)
    kw.setdefault("va", "center")
    ax.text(x, y, text, color=colour, **kw)


def panel(ax, letter: str, title: str = "") -> None:
    ax.set_title(f"{letter}  {title}" if title else letter, loc="left", color=TEXT)


def save(fig, name: str, *folders: Path) -> list:
    out = []
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        fig.savefig(path, bbox_inches=None)
        out.append(path)
    plt.close(fig)
    return out


def margins(fig, left=1.0, right=0.3, top=0.8, bottom=0.8, **kw) -> None:
    """subplots_adjust with margins in centimetres, so layouts survive a change of figure size."""
    w, h = fig.get_size_inches() / CM
    fig.subplots_adjust(left=left / w, right=1 - right / w, top=1 - top / h, bottom=bottom / h, **kw)


def fig_y(fig, cm_from_top: float) -> float:
    """Figure y coordinate of a point ``cm_from_top`` below the top edge."""
    return 1 - cm_from_top / (fig.get_size_inches()[1] / CM)
