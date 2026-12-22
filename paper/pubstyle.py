"""Common look of the preprint figures: sizes in mm, fonts, colours and names of the cases.

One name and one colour per case in every figure and in the text. Colours: Okabe-Ito (colour-blind safe).
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

MM = 1 / 25.4
TEXT_WIDTH = 164                       # mm, \textwidth of preprint.tex (A4, 2.3 cm margins)
INK, SOFT, FAINT, GRID, BAND = "#1a1a1a", "#5c5c5c", "#9a9a9a", "#e6e6e6", "#ececec"
BLUE, ORANGE, GREEN, PURPLE, SKY = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9"
SI_DARK = "#26384d"                    # precipitates in the maps (neutral slate, not a case colour)

# case key: (display name, colour, line style)
CASES = {
    "ref": ("Reference", INK, "-"),
    "PBE": ("PBE", BLUE, "-"),
    "PBEsol": ("PBEsol", ORANGE, "-"),
    "PBE-lit": ("PBE, published prefactors", BLUE, "--"),
    "PBEsol-lit": ("PBEsol, published prefactors", ORANGE, "--"),
    "mobility3": ("Mobility ×3", GREEN, "-"),
    "PBEsol_mobility3": ("Mobility ×3, PBEsol", ORANGE, "-"),
    "no_excess_vacancies": ("No excess vacancies", PURPLE, "-"),
    "gamma1": ("Interface energy factor 1.0", SKY, "-"),
    "ref_half_step": ("Reference, half time step", FAINT, "-"),
}


def mm(w, h):
    return (w * MM, h * MM)


def use(font_size=7.5):
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": font_size, "axes.labelsize": font_size, "axes.titlesize": font_size,
        "xtick.labelsize": font_size - 0.5, "ytick.labelsize": font_size - 0.5, "legend.fontsize": font_size - 0.5,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT,
        "axes.edgecolor": FAINT, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "lines.linewidth": 1.4, "lines.markersize": 4.5, "legend.frameon": False, "legend.handlelength": 1.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "mathtext.default": "regular",
    })


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def tag(ax, letter, title=None, x=0.0, y=1.03):
    """Bold panel letter at the top left of the axes, followed by a short header."""
    ax.text(x, y, f"$\\bf{{{letter}}}$" + (f"   {title}" if title else ""), transform=ax.transAxes,
            ha="left", va="bottom", fontsize=mpl.rcParams["font.size"] + 0.5, color=INK)


def save(fig, stem):
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=300)
    plt.close(fig)
