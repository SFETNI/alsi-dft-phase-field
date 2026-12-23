"""All figures of the preprint and the numbers quoted with them (phase-field environment, about one minute).

Fig. 1 fig1_overview   workflow, Si diffusivity, kinetic length of the interface reaction, maps at 700 K
Fig. 2 fig2_evolution  matrix Si and interface length per area during heating
Fig. 3 fig3_maps       Si maps at 500, 600 and 700 K
Fig. 4 fig4_ranking    effect of every input on three measures
Fig. 5 fig5_criterion  test of the kinetic length on the maps; interface length with and without the enlarged correction
Reads results/, kks/runs/full and, for Fig. 5, kks/runs/checks/channel735; writes paper/figures/ (PDF, PNG, numbers.json, series.json).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
KKS = HERE.parent / "kks"
sys.path[:0] = [str(KKS), str(KKS / "model"), str(HERE)]
import pubstyle as ps  # noqa: E402
from figure_kks import load as load_run  # noqa: E402
from pf_kks import kinetics  # noqa: E402
from pf_kks.materials import MaterialTables  # noqa: E402
from run_case import diffusion_data  # noqa: E402
from surface import specific_surface  # noqa: E402

OUT = HERE / "figures"
R, DX, LAMBDA, ALPHA = 8.314472, 0.5e-9, 1.25e-9, 2.2
TAB = MaterialTables.from_npz(KKS / "model" / "data" / "inputs" / "final_export.npz", 2.15, 0.01)
DIFF = {"KKS": "ref", "PBE": "PBE", "PBE-lit": "PBE-lit", "PBEsol": "PBEsol", "PBEsol-lit": "PBEsol-lit"}
SI_MAP = LinearSegmentedColormap.from_list("si", ["#ffffff", "#b9c6d4", ps.SI_DARK])
SIDE = 735 * DX * 1e9                      # nm
MATRIX_DISTANCE = 115                      # nm, largest distance of a matrix point to a precipitate at 400 K (check_numbers.py)
MEASURED = (2.02e-4, 136e3, 753, 893)      # Si in Al: D0 (m2/s), Q (J/mol), range (K); Fujikawa et al. 1978


def diffusivity(name, T):
    d = diffusion_data(name)
    return (d["D0"] or TAB.D0) * np.exp(-(d["QD"] or TAB.QD) / (R * T))


def history(run):
    h = np.load(KKS / "runs" / "full" / run / "history.npz")
    return h["T"], h["D"], h["L"]


def mobility_share(run, T, factor=1.0):
    """(1/M) / (1/M + kappa xi / (D sqrt(2 w))) with D (excess vacancies included) from the run; also checks L."""
    Th, Dh, Lh = history(run)
    D, L = np.interp(T, Th, Dh), np.interp(T, Th, Lh)
    g, A, V, xe = (TAB.at(T, q) for q in ("gamma", "A_alp", "Vm", "X_Si_fcc"))
    k2, w = kinetics.gradient_and_barrier(g, LAMBDA, ALPHA)
    a = 1 / (factor * kinetics.interface_mobility(T, 5.60e-8, 1.10e5))
    b = np.sqrt(k2) * (19 / 30) / V * 2 * A * (xe - 0.9999) ** 2 / (D * np.sqrt(2 * w))
    assert np.allclose(0.01 * g / k2 / (a + b), L, rtol=2e-2), run
    return a / (a + b)


def kinetic_length(run, T, factor=1.0, f_L=0.01):
    """Lambda (m): thickness of matrix with the resistance of the interface reaction, Vm D / (f_L M G'' dX^2); D from the run."""
    Th, Dh, _ = history(run)
    A, V, xe = (TAB.at(T, q) for q in ("A_alp", "Vm", "X_Si_fcc"))
    return np.interp(T, Th, Dh) * V / (f_L * factor * kinetics.interface_mobility(T, 5.60e-8, 1.10e5) * 2 * A * (xe - 0.9999) ** 2)


def si_map(run, T):
    """Si mole fraction nearest to T (the 700 K state comes from the history file, as in surface.py)."""
    d = KKS / "runs" / "full" / run
    if T == 700:
        return np.load(d / "history.npz")["X"][:, :, 0]
    maps = {float(np.load(f)["T_out"][-1]): f for f in (d / "saved_maps").glob("map*.npz")}
    return np.load(maps[min(maps, key=lambda q: abs(q - T))])["X"][:, :, 0]


def interface_series(run):
    """Interface length per area (1/um) at every saved map, the last point from the final state."""
    d = KKS / "runs" / "full" / run
    rows = sorted((float(np.load(f)["T_out"][-1]), f) for f in (d / "saved_maps").glob("map*.npz"))
    T = [t for t, _ in rows]
    S = [specific_surface(np.load(f)["eta"][:, :, 0].astype(float)) for _, f in rows]
    h = np.load(d / "history.npz")
    last = specific_surface(h["eta"][:, :, 0].astype(float))
    if float(h["T"][-1]) - T[-1] > 0.5:
        T.append(float(h["T"][-1]))
        S.append(last)
    else:
        S[-1] = last
    return np.array(T), np.array(S)


def show_map(ax, X):
    ax.imshow(X.T, origin="lower", cmap=SI_MAP, vmin=0, vmax=1, extent=(0, SIDE, 0, SIDE), interpolation="none",
              rasterized=True)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color("#c8c8c8")
        s.set_linewidth(0.5)


def scale_bar(ax, length=100):
    x0, y0 = SIDE / 2 - length / 2, 14          # bottom centre: empty between the arms of the cell walls
    ax.plot([x0, x0 + length], [y0, y0], color=ps.INK, lw=1.6, solid_capstyle="butt")
    ax.text(x0 + length / 2, y0 + 7, f"{length} nm", ha="center", va="bottom", fontsize=6.5,
            bbox={"fc": "white", "ec": "none", "pad": 0.6, "alpha": 0.85})


# ---------------------------------------------------------------- Fig. 1: overview
def jump_diagram(ax, x0, y0, s):
    """Schematic close-packed layer with the five jump frequencies of the model (not to scale)."""
    h = s * np.sqrt(3) / 2
    r = 0.23 * s
    site = {(i, j): (x0 + i * s + (j % 2) * s / 2, y0 + j * h) for i in range(5) for j in range(3)}
    si, vac, far = (1, 1), (2, 1), (4, 2)          # (2, 2) and (2, 0) are common neighbours of Si and the vacancy
    for k, (x, y) in site.items():
        if k == si:
            ax.add_patch(Circle((x, y), r * 1.12, fc=ps.SI_DARK, ec=ps.SI_DARK, lw=0.6, zorder=3))
            ax.text(x, y, "Si", ha="center", va="center", color="white", fontsize=6, fontweight="bold", zorder=4)
        elif k in (vac, far):
            ax.add_patch(Circle((x, y), r, fc="white", ec=ps.SOFT, lw=0.7, ls=(0, (2, 1.5)), zorder=3))
        else:
            ax.add_patch(Circle((x, y), r, fc="#eeeeee", ec="#c4c4c4", lw=0.5, zorder=2))

    def jump(a, b, label, rad, at, both=False):
        (xa, ya), (xb, yb) = site[a], site[b]
        ax.add_patch(FancyArrowPatch((xa, ya), (xb, yb), connectionstyle=f"arc3,rad={rad}",
                                     arrowstyle="<|-|>" if both else "-|>", mutation_scale=6, lw=0.9, color=ps.INK,
                                     shrinkA=r * 2.83 + 0.8, shrinkB=r * 2.83 + 0.8, zorder=5))
        ax.text(*at, label, ha="center", va="center", fontsize=7.2, zorder=6,
                bbox={"fc": "white", "ec": "none", "pad": 0.3, "alpha": 0.9})
    xs, ys = site[si]
    xv, yv = site[vac]
    jump(vac, si, "$w_2$", 0.7, ((xs + xv) / 2, ys - 0.5 * s))
    jump(vac, (2, 2), "$w_1$", -0.6, (xv + 0.12 * s, yv + 0.72 * h))
    jump(vac, (3, 1), "$w_3$, $w_4$", 0.0, ((xv + site[(3, 1)][0]) / 2, yv - 0.36 * s), both=True)
    jump(far, (4, 1), "$w_0$", -0.6, (site[far][0] + 0.62 * s, site[far][1] - 0.5 * h))


def box(ax, x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc="#f7f7f7", ec="#d7d7d7",
                                lw=0.6, zorder=0))
    ax.text(x + 2, y + h - 2, title, ha="left", va="top", fontsize=7.5, fontweight="bold", color=ps.INK)


def arrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=8, lw=1.0, color=ps.SOFT))


def figure1(Q, interface700):
    W, H = ps.TEXT_WIDTH, 128
    fig = plt.figure(figsize=ps.mm(W, H))

    def axes(x, y, w, h, **kw):
        return fig.add_axes([x / W, y / H, w / W, h / H], **kw)

    # a: workflow
    a = axes(0, 82, W, 44)
    a.set_xlim(0, W)
    a.set_ylim(0, 44)
    a.set_aspect("equal")
    a.axis("off")
    a.text(0, 43.5, "$\\bf{a}$", ha="left", va="top", fontsize=8)
    y, h = 1, 39
    box(a, 4, y, 40, h, "First principles")
    a.text(6, y + h - 7, "Si–vacancy jumps in fcc Al", fontsize=6.5, color=ps.SOFT, va="top")
    jump_diagram(a, 8.5, 11.0, 7.2)
    a.text(6, y + 2.2, "PBE, PBEsol; 108-site cells", fontsize=6.5, color=ps.SOFT)
    arrow(a, 44.5, 49.5, y + h / 2)
    box(a, 50, y, 36, h, "Five-frequency model")
    a.text(52, y + h - 9, "$D_{Si} = a^2 C_v\\, w_2 f_2\\, \\exp(-E_b/k_BT)$", fontsize=6.5, va="top")
    a.text(52, y + h - 16.5, "activation energy (kJ/mol)", fontsize=6.5, color=ps.SOFT, va="top")
    for i, (k, name) in enumerate((("PBE", "PBE"), ("PBEsol", "PBEsol"), ("KKS", "Reference"))):
        c = ps.CASES[DIFF[k]][1]
        yy = y + h - 22.5 - 5 * i
        a.plot([53, 57], [yy, yy], color=c, lw=1.6, solid_capstyle="butt")
        a.text(58.5, yy, name, fontsize=7, va="center")
        a.text(84, yy, f"{Q[k]:.1f}", fontsize=7, va="center", ha="right")
    arrow(a, 86.5, 91.5, y + h / 2)
    box(a, 92, y, 36, h, "Phase-field model")
    a.text(94, y + h - 7, "two resistances in series", fontsize=6.5, color=ps.SOFT, va="top")
    for x, lab, sub in ((96, "$1/M$", "interface\nreaction"), (113, "$\\propto 1/D$", "matrix\ndiffusion")):
        a.add_patch(Rectangle((x, y + 18), 12, 7, fc="white", ec=ps.INK, lw=0.8))
        a.text(x + 6, y + 21.5, lab, ha="center", va="center", fontsize=7)
        a.text(x + 6, y + 16.5, sub, ha="center", va="top", fontsize=6.5, color=ps.SOFT, linespacing=1.0)
    a.plot([93.5, 96], [y + 21.5] * 2, color=ps.INK, lw=0.8)
    a.plot([108, 113], [y + 21.5] * 2, color=ps.INK, lw=0.8)
    a.plot([125, 126.5], [y + 21.5] * 2, color=ps.INK, lw=0.8)
    a.text(94, y + 2.2, "the larger one limits growth", fontsize=6.5, color=ps.SOFT)
    arrow(a, 128.5, 133.5, y + h / 2)
    box(a, 134, y, 30, h, "Microstructure")
    m = axes(140.5, y + 82 + 5.5, 22, 22)
    show_map(m, si_map("ref", 400))
    a.text(136, y + 2.2, "73 Si precipitates, 2D", fontsize=6.5, color=ps.SOFT)
    a.text(136, y + h - 7, "400 → 700 K, 20 K/min", fontsize=6.5, color=ps.SOFT, va="top")

    # b: diffusivity
    b = axes(13, 10, 44, 62)
    T = np.linspace(400, 900, 200)
    for k in ("KKS", "PBE", "PBEsol", "PBE-lit", "PBEsol-lit"):
        name, c, ls = ps.CASES[DIFF[k]]
        b.semilogy(1000 / T, diffusivity(k, T), color=c, ls=ls, lw=1.4 if ls == "-" else 1.0)
    Tm = np.linspace(MEASURED[2], MEASURED[3], 20)
    b.semilogy(1000 / Tm, MEASURED[0] * np.exp(-MEASURED[1] / (R * Tm)), color="#009e73", lw=3.2, alpha=0.75, solid_capstyle="butt", zorder=1)
    b.axvspan(1000 / 700, 1000 / 400, color=ps.BAND, lw=0, zorder=0)
    b.text(1000 / 550, 4e-12, "heating 400–700 K", ha="center", va="top", fontsize=6.5, color=ps.SOFT)
    ticks = [900, 700, 600, 500, 400]
    b.set_xticks([1000 / t for t in ticks], [str(t) for t in ticks])
    b.set_xlim(1000 / 920, 1000 / 390)
    b.set_ylim(1e-25, 1e-11)
    b.set_xlabel("Temperature (K), inverse scale")
    b.set_ylabel("Si diffusivity (m²/s)", labelpad=0.5)
    x5 = 1000 / 500
    d1, d2 = diffusivity("PBE", 500.0), diffusivity("PBEsol", 500.0)
    b.annotate("", (x5, d2), (x5, d1), arrowprops={"arrowstyle": "<->", "lw": 0.7, "color": ps.INK, "shrinkA": 0, "shrinkB": 0})
    b.text(x5 - 0.03, d2 / 3, f"×{d1 / d2:.0f} at 500 K", fontsize=6.5, va="top", ha="right")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=ps.CASES[k][1], ls=ls, lw=1.2) for k, ls in (("ref", "-"), ("PBE", "-"), ("PBEsol", "-"), ("PBE", "--"))]
    hs.append(Line2D([], [], color="#009e73", lw=3.2, alpha=0.75))
    b.legend(hs, ["Reference", "PBE", "PBEsol", "published prefactors", "measured"], loc="lower left", handlelength=1.8,
             borderaxespad=0.2)
    ps.grid(b)
    ps.tag(b, "b", "Diffusivity")

    # c: kinetic length
    c = axes(70, 10, 47, 62)
    T = np.linspace(410, 699, 300)
    for run in ("ref", "PBE", "PBEsol", "no_excess_vacancies"):
        name, col, _ = ps.CASES[run]
        c.semilogy(T, kinetic_length(run, T) * 1e9, color=col, lw=1.0 if run == "no_excess_vacancies" else 1.4)
    c.text(520, 1.6e4, "Reference", color=ps.CASES["ref"][1], fontsize=6.5)
    c.text(462, 5e3, "PBE", color=ps.CASES["PBE"][1], fontsize=6.5)
    c.text(411, 800, "PBEsol", color=ps.CASES["PBEsol"][1], fontsize=6.5)
    c.text(405, 14, "No excess\nvacancies", color=ps.CASES["no_excess_vacancies"][1], fontsize=6.5, va="top", linespacing=1.0)
    c.axvspan(450, 580, color=ps.BAND, lw=0, zorder=0)
    c.axvspan(600, 700, color=ps.BAND, lw=0, zorder=0)
    c.text(515, 1.2, "precipitation", ha="center", fontsize=6.5, color=ps.SOFT)
    c.text(650, 1.2, "coarsening", ha="center", fontsize=6.5, color=ps.SOFT)
    c.axhline(MATRIX_DISTANCE, color=ps.INK, lw=0.7, ls=(0, (3, 2)))
    c.text(697, 1.6e5, "interface\nreaction limits", fontsize=6.5, color=ps.SOFT, va="top", ha="right", linespacing=1.0)
    c.text(404, 130, "largest\nmatrix distance", fontsize=6.5, color=ps.INK, va="bottom", linespacing=1.0)
    c.set_xlim(400, 700)
    c.set_ylim(1, 3e5)
    c.set_xlabel("Temperature (K), heating at 20 K/min")
    c.set_ylabel("Kinetic length $\\Lambda$ (nm)", labelpad=0.5)
    ps.grid(c)
    ps.tag(c, "c", "What limits growth")

    # d: maps at 700 K
    for i, run in enumerate(("PBE", "PBEsol")):
        name, col, _ = ps.CASES[run]
        ax = axes(135, 41.5 - 31.5 * i, 27, 27)
        show_map(ax, si_map(run, 700))
        ax.text(0, 1.03, name, transform=ax.transAxes, color=col, fontsize=7, fontweight="bold", va="bottom")
        ax.text(1, 1.03, f"{interface700[run]:.1f} µm⁻¹", transform=ax.transAxes, fontsize=6.5, va="bottom",
                ha="right", color=ps.SOFT)
        if i == 1:
            scale_bar(ax)
    fig.text(134 / W, 75.0 / H, "$\\bf{d}$   Maps at 700 K", fontsize=8, va="bottom")
    ps.save(fig, OUT / "fig1_overview")


# ---------------------------------------------------------------- Fig. 2: evolution
def band(ax, x, ys, color, label, ls="-"):
    y = np.array(ys)
    ax.plot(x, y.mean(0), color=color, ls=ls, label=label, solid_capstyle="round")
    if len(y) > 1:
        ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.2, lw=0)


def figure2(runs, series):
    fig, axes = plt.subplots(2, 2, figsize=ps.mm(ps.TEXT_WIDTH, 104), sharex=True, sharey="row", constrained_layout=True)
    cols = {"Diffusion data": ("ref", "PBE", "PBEsol"), "Other inputs, reference diffusion data": ("ref", "mobility3", "no_excess_vacancies")}
    Tg = np.linspace(410, 700, 291)
    for c, (title, keys) in enumerate(cols.items()):
        for k in keys:
            name, col, ls = ps.CASES[k]
            members = [m for m in (k, k + "_a1", k + "_a2") if m in runs]
            band(axes[0, c], runs[members[0]]["T"], [runs[m]["X"] for m in members], col, name, ls)
            band(axes[1, c], Tg, [np.interp(Tg, *series[m]) for m in members], col, name, ls)
        axes[0, c].legend(loc="upper right")
        axes[1, c].set_xlabel("Temperature (K), heating at 20 K/min")
        ps.tag(axes[0, c], "ab"[c], title)
        ps.tag(axes[1, c], "cd"[c])
    axes[0, 0].set_ylabel("Si in the matrix (at.%)")
    axes[1, 0].set_ylabel("Interface length per area $\\ell$ (µm⁻¹)")
    axes[0, 0].set_ylim(0, 2.6)
    axes[1, 0].set_ylim(6, 24)
    for ax in axes.flat:
        ps.grid(ax)
        ax.set_xlim(400, 700)
        ax.axvspan(600, 700, color=ps.BAND, lw=0, zorder=0)
    axes[1, 0].text(650, 23, "coarsening", ha="center", va="top", fontsize=6.5, color=ps.SOFT)
    ps.save(fig, OUT / "fig2_evolution")


# ---------------------------------------------------------------- Fig. 3: maps
def figure3(interface700):
    temps, runs = (500, 600, 700), ("ref", "PBE", "PBEsol")
    fig, axes = plt.subplots(3, 3, figsize=ps.mm(118, 128), constrained_layout=True)
    for c, run in enumerate(runs):
        name, col, _ = ps.CASES[run]
        for r, T in enumerate(temps):
            ax = axes[r, c]
            show_map(ax, si_map(run, T))
            if r == 0:
                ax.set_title(name, color=col, fontweight="bold", fontsize=7.5)
            if c == 0:
                ax.set_ylabel(f"{T} K", fontsize=7.5)
            if T == 700:
                ax.set_xlabel(f"$\\ell$ = {interface700[run]:.1f} µm⁻¹", fontsize=7, labelpad=2)
    scale_bar(axes[2, 0])
    sm = plt.cm.ScalarMappable(cmap=SI_MAP, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=axes, location="bottom", shrink=0.45, aspect=28, pad=0.02)
    cb.set_label("Si mole fraction")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    ps.save(fig, OUT / "fig3_maps")


# ---------------------------------------------------------------- Fig. 4: ranking
GROUPS = [("Diffusion data", ["ref", "PBE", "PBE-lit", "PBEsol", "PBEsol-lit"]),
          ("Other inputs", ["mobility3", "PBEsol_mobility3", "no_excess_vacancies", "gamma1"]),
          ("Numerical check", ["ref_half_step"])]


def dot_color(k):
    if k in ("PBE", "PBE-lit"):
        return ps.BLUE
    if k.startswith("PBEsol"):
        return ps.ORANGE
    return ps.INK if k != "ref_half_step" else ps.FAINT


def figure4(data):
    rows, labels, y = [], [], 0.0
    for gi, (group, keys) in enumerate(GROUPS):
        if gi:
            y += 0.7
        rows.append((None, y, group))
        y += 1
        for k in keys:
            n = len(data[k])
            rows.append((k, y, f"{ps.CASES[k][0]}" + (f"  ({n} runs)" if n > 1 else "")))
            y += 1
    fig, axes = plt.subplots(1, 3, figsize=ps.mm(ps.TEXT_WIDTH, 80), sharey=True, constrained_layout=True)
    panels = [("half", "Precipitation", "Half-drop temperature $T_{1/2}$ (K)", (488, 536), 1.5),
              ("surface", "Coarsening", "Interface length per area\n$\\ell$ at 700 K (µm⁻¹)", (8, 18), 0.4),
              ("dissolved", "Dissolution", "Precipitates dissolved,\n600 to 700 K", (-0.8, 17), 0.7)]
    for ax, (key, title, xlabel, lim, near), letter in zip(axes, panels, "abc"):
        ref = [r[key] for r in data["ref"]]
        ax.axvspan(min(ref), max(ref), color=ps.BAND, lw=0, zorder=0)
        ax.axvline(np.mean(ref), color="#cfcfcf", lw=0.8, zorder=0)
        for k, yy, _ in rows:
            if k is None:
                continue
            v = [r[key] for r in data[k]]
            off = [0.22 * sum(abs(q - w) < near for w in v[:i]) for i, q in enumerate(v)]
            ax.plot(v, [yy - 0.11 * (len(v) > 1 and max(off) > 0) + o for o in off], "o", ms=4.6,
                    color=dot_color(k), mec="white", mew=0.6, clip_on=False, zorder=3)
        ax.set_xlim(*lim)
        ax.set_xlabel(xlabel)
        ps.grid(ax, "x")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ps.tag(ax, letter, title)
    axes[0].set_yticks([yy for _, yy, _ in rows], [t for _, _, t in rows])
    for lab, (k, _, _) in zip(axes[0].get_yticklabels(), rows):
        if k is None:
            lab.set_fontweight("bold")
            lab.set_color(ps.INK)
        else:
            lab.set_color(ps.INK)
    axes[0].set_ylim(y - 0.4, -0.6)
    axes[1].set_xticks([8, 10, 12, 14, 16, 18])
    ps.save(fig, OUT / "fig4_ranking")


# ---------------------------------------------------------------- Fig. 5: test of the criterion
def figure5(series):
    sys.path.insert(0, str(KKS / "checks"))
    from kinetic_length import CONTROL, CORRECTED, OFFSET, screening_all
    rows, d = screening_all()
    fig, (a, b) = plt.subplots(1, 2, figsize=ps.mm(ps.TEXT_WIDTH, 74), constrained_layout=True, width_ratios=(1.25, 1))
    x = np.logspace(0.3, 5.4, 400)
    a.plot(x, (x + OFFSET) / (x + OFFSET + d), color=ps.FAINT, lw=1.2, zorder=1)
    a.plot(x, x / (x + d), color=ps.FAINT, lw=1.2, ls=(0, (4, 2)), zorder=1)
    a.text(2.3, 0.42, "as calibrated", fontsize=6.5, color=ps.SOFT, ha="left", va="bottom")
    a.text(50, 0.325, "corrected", fontsize=6.5, color=ps.SOFT, ha="left", va="center")
    marks = {"PBE-lit": "D", "PBEsol-lit": "D", "mobility3": "s", "PBEsol_mobility3": "s"}
    for k, q in rows.items():
        base = k.replace(CONTROL, "")
        m, col = "^" if k in CORRECTED else marks.get(k, "o"), ps.INK if k == "mobility3" else ps.CASES[base][1]
        slow = q[:, 3] < 37                                            # Si has not yet diffused over the mean matrix distance
        a.plot(q[~slow, 1], q[~slow, 2], m, ms=4.2, color=col, mec="white", mew=0.5, zorder=3)
        a.plot(q[slow, 1], q[slow, 2], m, ms=3.6, color="white", mec=col, mew=0.7, zorder=2)
    a.set_xscale("log")
    a.set_xlim(2, 2.5e5)
    a.set_ylim(0.2, 1.05)
    a.set_xlabel("Kinetic length $\\Lambda$ (nm)")
    a.set_ylabel("Supersaturation at the precipitates,\nrelative to the far matrix")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, mec="white", mew=0.5, label=n) for c, n in
               ((ps.INK, "Reference"), (ps.BLUE, "PBE"), (ps.ORANGE, "PBEsol"), (ps.PURPLE, "No excess vacancies"))]
    handles += [plt.Line2D([], [], marker=m, ls="", color=ps.SOFT, mec="white", mew=0.5, label=n) for m, n in
                (("D", "Published prefactors"), ("s", "Mobility ×3"), ("^", "Corrected $L$"))]
    a.legend(handles=handles, loc="lower right", handletextpad=0.2, labelspacing=0.3, borderaxespad=0.2)
    ps.grid(a)
    ps.tag(a, "a", "Test of the kinetic length")
    b.axvspan(600, 700, color=ps.BAND, lw=0, zorder=0)
    for k in ("PBEsol", "PBE", "ref"):
        name, col, _ = ps.CASES[k]
        b.plot(*series[k], color=col)
        T, y = interface_series(CONTROL + k)
        b.plot(T, y, color=col, ls=(0, (4, 2)))
        b.text(703, series[k][1][-1], name, color=col, fontsize=6.5, va="center", clip_on=False)
    b.legend(handles=[plt.Line2D([], [], color=ps.SOFT, label="as calibrated"), plt.Line2D([], [], color=ps.SOFT, ls=(0, (4, 2)), label="corrected $L$")],
             loc="lower left", handlelength=2.4)
    b.set_xlim(500, 700)
    b.set_ylim(6, 24)
    b.set_xlabel("Temperature (K), heating at 20 K/min")
    b.set_ylabel("Interface length per area $\\ell$ (µm⁻¹)")
    ps.grid(b)
    ps.tag(b, "b", "Share of the calibration")
    ps.save(fig, OUT / "fig5_criterion")


def main():
    ps.use()
    OUT.mkdir(exist_ok=True)
    names = sorted(p.name for p in (KKS / "runs" / "full").iterdir() if (p / "history.npz").exists())
    runs = {n: load_run(n) for n in names}
    series = {n: interface_series(n) for n in names}
    data = {k: [runs[m] for m in (k, k + "_a1", k + "_a2") if m in runs] for k in ps.CASES}
    interface700 = {k: runs[k]["surface"] for k in ("ref", "PBE", "PBEsol")}
    for k in interface700:
        assert abs(series[k][1][-1] - interface700[k]) < 1e-9, k
    Q ={k: (diffusion_data(k)["QD"] or TAB.QD) / 1e3 for k in ("KKS", "PBE", "PBEsol")}
    figure1(Q, interface700)
    figure2(runs, series)
    figure3(interface700)
    figure4(data)
    figure5(series)
    (OUT / "series.json").write_text(json.dumps({n: {"T": s[0].round(2).tolist(), "interface_per_um": s[1].round(4).tolist()}
                                                 for n, s in series.items()}, indent=0))
    T = np.array([450, 500, 550, 600, 650, 690.0])
    out = {"T": T.tolist(), "D_no_excess": {k: diffusivity(k, T).tolist() for k in DIFF}}
    out["D_in_run"] = {r: np.interp(T, *history(r)[:2]).tolist() for r in ("ref", "PBE", "PBEsol", "PBE-lit", "PBEsol-lit", "no_excess_vacancies")}
    out["mobility_share"] = {r: mobility_share(r, T, f).tolist() for r, f in
                             (("ref", 1), ("PBE", 1), ("PBEsol", 1), ("PBEsol-lit", 1), ("mobility3", 3), ("PBEsol_mobility3", 3), ("no_excess_vacancies", 1))}
    out["kinetic_length_nm"] = {r: (kinetic_length(r, T, f) * 1e9).tolist() for r, f in
                                (("ref", 1), ("PBE", 1), ("PBEsol", 1), ("PBE-lit", 1), ("PBEsol-lit", 1), ("mobility3", 3), ("PBEsol_mobility3", 3), ("no_excess_vacancies", 1))}
    out["interface_energy_J_m2"] = TAB.at(T, "gamma").tolist()
    (OUT / "numbers.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        for a, b in (v.items() if isinstance(v, dict) else [("", v)]):
            print(f"{k:22s}{a:22s}", " ".join(f"{q:9.3g}" for q in b))


if __name__ == "__main__":
    main()
