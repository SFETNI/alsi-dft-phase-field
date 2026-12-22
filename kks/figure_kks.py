"""Figure: matrix Si and number of precipitates against temperature, and the ranking table (reads runs/full only).

Left column: diffusion data. Right column: other model inputs. With several arrangements (_a1, _a2) the line is
the mean and the band the range. Writes figures/kks_overview and kks_ranking (.png, .pdf) and figures/ranking.csv.
Interface length per area at 700 K: surface.py. "Dissolved" and "merged" count the precipitates lost between 600 and 700 K (losses.py).
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyse import particles
from losses import steps
from surface import at as surface

ROOT = Path(__file__).resolve().parent
RUNS, OUT = ROOT / "runs" / "full", ROOT / "figures"
INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"
COLUMNS = {
    "Diffusion data": {"ref": ("Model tables", INK), "PBE": ("PBE", "#257de0"), "PBEsol": ("PBEsol", "#f47230")},
    "Other inputs": {"ref": ("Reference", INK), "mobility3": ("Mobility x3", "#00b894"),
                     "no_excess_vacancies": ("No excess vacancies", "#6a4ce2")},
}
NAMES = {"ref": "Reference (model tables)", "ref_half_step": "Half the time step", "PBE": "PBE",
         "PBE-lit": "PBE, published prefactors", "PBEsol": "PBEsol", "PBEsol-lit": "PBEsol, published prefactors",
         "mobility3": "Mobility x3", "PBEsol_mobility3": "Mobility x3, PBEsol", "gamma1": "Interface energy factor 1.0",
         "no_excess_vacancies": "No excess vacancies"}


def load(name):
    d = RUNS / name
    if not (d / "history.npz").exists():
        return None
    h = np.load(d / "history.npz")
    maps = sorted((float(np.load(f)["T_out"][-1]), f) for f in (d / "saved_maps").glob("map*.npz"))
    pts = [(T, *particles(np.load(f)["eta"][:, :, 0], 0.5e-9)) for T, f in maps]
    pts.append((float(h["T"][-1]), *particles(h["eta"][:, :, 0], 0.5e-9)))
    keep = h["T"] > 405
    x, T = h["X_al_mean"][keep], h["T"][keep]
    grid = np.arange(400, 700, 1.0)
    late = steps(d)
    late = late[late[:, 0] > 601]
    return {"surface": surface(name, 700), "dissolved": int(late[:, 3].sum()), "merged": int(late[:, 4].sum()), "T": grid, "X": 100 * np.interp(grid, h["T"], h["X_al_mean"]), "map_T": np.round([q[0] for q in pts], 0),
            "n": np.array([q[1] for q in pts]), "r": np.array([q[2] for q in pts]),
            "half": float(T[np.argmax(x < (x[0] + x.min()) / 2)])}


def ensemble(name):
    return [r for r in (load(name), load(name + "_a1"), load(name + "_a2")) if r]


def spread(ax, x, runs, key, color, label):
    y = np.array([r[key] for r in runs])
    ax.plot(x, y.mean(0), color=color, lw=2, label=label, solid_capstyle="round")
    if len(y) > 1:
        ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.18, lw=0)


def ranking(data):
    """One row per case, one dot per run; grey band = range of the three reference runs."""
    rows = [k for k in ("ref", "PBE", "PBE-lit", "PBEsol", "PBEsol-lit", "mobility3", "PBEsol_mobility3",
                        "no_excess_vacancies", "gamma1", "ref_half_step") if data[k]]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.5), sharey=True, constrained_layout=True)
    panels = [("half", "Precipitation", "Matrix Si has half\ndropped at (K)"),
              ("surface", "Interface left", "Interface length per area\nat 700 K (1/µm)"),
              ("dissolved", "Dissolved", "Precipitates dissolved,\n600 to 700 K")]
    near = {"half": 1.5, "surface": 0.5, "dissolved": 0.7}          # closer dots are drawn below each other
    for ax, (key, title, xlabel), tag in zip(axes, panels, "abc"):
        ref = [r[key] for r in data["ref"]]
        ax.axvspan(min(ref), max(ref), color="#d9d9d9", lw=1.5, zorder=0)
        for y, k in enumerate(rows):
            v = [r[key] for r in data[k]]
            color = INK if k in ("ref", "ref_half_step") else "#257de0"
            at = [y + 0.3 * sum(abs(q - w) < near[key] for w in v[:i]) for i, q in enumerate(v)]
            ax.plot(v, at, "o", ms=7, color=color, mec="white", mew=1, clip_on=False, zorder=3)
        ax.set_title(f"({tag}) {title}", loc="left", fontsize=10, color=INK, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_yticks(range(len(rows)), [f"{NAMES[k]}, {len(data[k])} run{'s' * (len(data[k]) > 1)}" for k in rows], color=INK)
    axes[0].invert_yaxis()
    axes[0].set_xlim(488, 536)
    axes[1].set_xlim(8, 18)
    axes[1].set_xticks([8, 10, 12, 14, 16, 18])
    axes[2].set_xlim(-0.8, 17)
    fig.savefig(OUT / "kks_ranking.png", dpi=200)
    fig.savefig(OUT / "kks_ranking.pdf")


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": SOFT,
                         "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID, "pdf.fonttype": 42})
    data = {k: ensemble(k) for k in NAMES}
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), sharex=True, sharey="row", constrained_layout=True)
    for c, (title, cases) in enumerate(COLUMNS.items()):
        for key, (label, color) in cases.items():
            if data[key]:
                spread(axes[0, c], data[key][0]["T"], data[key], "X", color, label)
                spread(axes[1, c], data[key][0]["map_T"], data[key], "n", color, label)
        axes[0, c].set_title(title, loc="left", fontsize=10, color=INK, fontweight="bold")
        axes[0, c].legend(frameon=True, facecolor="white", edgecolor="none", framealpha=1, labelcolor=SOFT, loc="upper right")
        axes[1, c].set_xlabel("Temperature (K), heating at 20 K/min")
    axes[0, 0].set_ylabel("Si in the matrix (at. %)")
    axes[1, 0].set_ylabel("Number of precipitates")
    for ax, tag in zip(axes.flat, "abcd"):
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xlim(400, 700)
        ax.set_ylim(bottom=0)
        ax.text(0.015, 0.04, f"({tag})", transform=ax.transAxes, color=INK)
    fig.savefig(OUT / "kks_overview.png", dpi=200)
    fig.savefig(OUT / "kks_overview.pdf")

    ranking(data)
    with open(OUT / "ranking.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "arrangements", "half drop of matrix Si (K)", "min", "max", "number at 650 K",
                    "number at 700 K", "min", "max", "mean radius at 700 K (nm)", "dissolved 600 to 700 K", "min", "max", "merged 600 to 700 K",
                    "interface length per area at 700 K (1/um)", "min", "max"])
        for key, runs in data.items():
            if not runs:
                continue
            half, n7 = [r["half"] for r in runs], [int(r["n"][-1]) for r in runs]
            n650 = [r["n"][np.argmin(abs(r["map_T"] - 650))] for r in runs]
            w.writerow([NAMES[key], len(runs), *(f"{q:.1f}" for q in (np.mean(half), min(half), max(half))),
                        f"{np.mean(n650):.1f}", f"{np.mean(n7):.1f}", min(n7), max(n7),
                        f"{np.mean([r['r'][-1] for r in runs]):.1f}", f"{np.mean([r['dissolved'] for r in runs]):.1f}",
                        min(r["dissolved"] for r in runs), max(r["dissolved"] for r in runs),
                        f"{np.mean([r['merged'] for r in runs]):.1f}",
                        *(f"{q([r['surface'] for r in runs]):.1f}" for q in (np.mean, min, max))])
    print((OUT / "ranking.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
