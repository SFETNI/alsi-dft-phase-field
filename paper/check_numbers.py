"""Recompute the numbers quoted in preprint.tex from the raw results and check that the text contains them.

python paper/check_numbers.py   (needs numpy, scipy, numba; about one minute). Exit code 1 if anything disagrees.
--dft-only checks the DFT part alone and does not need the simulation data in kks/runs/full.
Not covered: values taken from the literature, and the convergence tests of results/RESULTS.md (cutoff, 256 sites, solver comparison).
"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "kks"), str(ROOT / "kks" / "model"), str(ROOT / "kks" / "checks"), str(HERE)]
from alsi_dft import diffusion  # noqa: E402
from figure_kks import load as load_run  # noqa: E402
from losses import steps  # noqa: E402
from make_figures import MATRIX_DISTANCE, MEASURED, R, diffusivity, history, kinetic_length  # noqa: E402
from kinetic_length import CALIBRATED, CORRECTED, OFFSET, flatness, matrix_distance, region_gap, screening_all  # noqa: E402
from surface import at as surface  # noqa: E402

TEX = re.sub(r"\s+", " ", (HERE / "preprint.tex").read_text(encoding="utf-8"))
bad = 0
DFT_ONLY = "--dft-only" in sys.argv
NAMES = [] if DFT_ONLY else sorted(p.name for p in (ROOT / "kks/runs/full").iterdir() if (p / "history.npz").exists())
with ThreadPoolExecutor(6) as pool:
    RUN = dict(zip(NAMES, pool.map(load_run, NAMES)))
    STEPS = dict(zip(NAMES, pool.map(lambda n: steps(ROOT / "kks/runs/full" / n), NAMES)))
load = RUN.get


def ensemble(name):
    return [RUN[name], RUN[name + "_a1"], RUN[name + "_a2"]]


def check(what, value, text):
    """text: the exact piece of LaTeX that must be in the paper; it must contain the value as formatted here."""
    global bad
    ok = value in text and text in TEX
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} {what}: {value}")


# DFT part, from the total energies
D = {}
for F in ("PBE", "PBEsol"):
    s = json.loads((ROOT / "results/2026-12-16/step3" / F / "summary.json").read_text())
    e = s["dense"]["energies_eV"]
    n = s["sites"]
    Ef = e["pure_vacancy"] - (n - 1) / n * e["perfect"]
    Eb = e["si_v_1nn"] + e["perfect"] - e["si_sub"] - e["pure_vacancy"]
    b = {"w0": e["w0_saddle"] - e["pure_vacancy"], "w1": e["w1_saddle"] - e["si_v_1nn"], "w2": e["w2_saddle"] - e["si_v_1nn"],
         "w3": {k: e[f"w3_{k}nn_saddle"] - e["si_v_1nn"] for k in (2, 3, 4)},
         "w4": {k: e[f"w3_{k}nn_saddle"] - e[f"w3_{k}nn_final"] for k in (2, 3, 4)}}
    T = np.arange(500, 901, 10.0)
    d = diffusion.diffusivities(T, b, s["a_Al_A"], Ef, Eb)
    si, al = diffusion.arrhenius_fit(T, d["D_Si"]), diffusion.arrhenius_fit(T, d["D_Al"])
    D[F] = {"Ef": Ef, "Eb": Eb, "b": b, "D": d["D_Si"], "Q": si["Q_kJ_mol"], "D0": si["D0_m2_s"], "QAl": al["Q_kJ_mol"],
            "db": max(abs(b["w4"][k] - b["w3"][k] - Eb) for k in (2, 3, 4)) * 1e3, "a": s["a_Al_A"]}
P, S = D["PBE"], D["PBEsol"]
for name, key in (("Ef", "Ef"), ("Eb", "Eb")):
    a, c = f"{P[key]:.3f}", f"{S[key]:.3f}"
    row = f"& {a} & {c} &" if key == "Ef" else f"& ${a}$ & ${c}$ &"
    check(name, row, row)
for i in (0, 1, 2):
    row = f"$E_{i}$ & {P['b'][f'w{i}']:.3f} & {S['b'][f'w{i}']:.3f} &"
    check(f"E{i}", row, row)
for i in (3, 4):
    row = f"$E_{i}$ & " + " & ".join(" / ".join(f"{x['b'][f'w{i}'][k]:.3f}" for k in (2, 3, 4)) for x in (P, S)) + " &"
    check(f"E{i}", row, row)
row = f"$Q$ for Si (kJ/mol) & {P['Q']:.1f} & {S['Q']:.1f} &"
check("Q Si", row, row)
row = f"$Q$ for Al (kJ/mol) & {P['QAl']:.1f} & {S['QAl']:.1f} &"
check("Q Al", row, row)
row = " & ".join(rf"\num{{{x['D0'] * 1e6:.2f}e-6}}" for x in (P, S))
check("D0", row, row)
check("dQ", f"{S['Q'] - P['Q']:.1f}", r"changes $Q$ by \SI{13.5}{kJ/mol}")
r = P["D"] / S["D"]
check("PBE/PBEsol", f"{r[0]:.0f}", r"a factor of 27 at \SI{500}{K}, 11 at")
check("PBE/PBEsol 700", f"{r[20]:.0f}", r"11 at \SI{700}{K} and 6.4 at")
check("PBE/PBEsol 900", f"{r[-1]:.1f}", r"6.4 at \SI{900}{K}")
check("detailed balance (meV)", f"{np.ceil(max(P['db'], S['db'])):.0f}", r"within \SI{13}{meV}")
check("lattice", f"{P['a']:.3f}", r"\SI{4.039}{\angstrom} (PBE)")
check("lattice", f"{S['a']:.3f}", r"\SI{4.014}{\angstrom} (PBEsol)")
check("prefactor", f"{1.6 * np.exp(1.2):.1f}", "multiplies $D_0$ by 5.3")
check("tables/PBE 700", f"{diffusivity('KKS', 700.) / diffusivity('PBE', 700.):.1f}", "a factor of 4.9 (PBE)")
check("tables/PBEsol 700", f"{diffusivity('KKS', 700.) / diffusivity('PBEsol', 700.):.0f}", r"52 (PBEsol) at \SI{700}{K}")
q = [diffusivity("KKS", t) / diffusivity("PBE-lit", t) for t in np.arange(700.0, 901, 10)]
if not (0.7 < min(q) and max(q) < 1.31):
    bad += 1
    print("BAD PBE-lit against tables", min(q), max(q))

m = {k: [diffusivity(k, t) / (MEASURED[0] * np.exp(-MEASURED[1] / (R * t))) for t in MEASURED[2:]] for k in ("PBE", "PBEsol", "PBE-lit", "PBEsol-lit")}
check("PBE below measurement", f"{1 / m['PBE'][0]:.1f} to {1 / m['PBE'][1]:.1f}", "a factor of 2.3 to 4.6 with the default prefactors")
check("PBE-lit above measurement", f"{m['PBE-lit'][1]:.1f} to {m['PBE-lit'][0]:.1f}", "above them by 1.2 to 2.3")
check("PBEsol below measurement", f"{1 / m['PBEsol'][0]:.0f} to {1 / m['PBEsol'][1]:.0f}", "PBEsol lies below them by 21 to 30")
check("PBEsol-lit below measurement", f"{1 / m['PBEsol-lit'][0]:.1f} to {1 / m['PBEsol-lit'][1]:.1f}", "by 4.0 to 5.6, respectively")

if DFT_ONLY:
    print("\nDFT numbers agree; phase-field part not checked" if not bad else f"\n{bad} problems")
    sys.exit(bool(bad))

# Phase-field part
G = {k: ensemble(k) for k in ("ref", "PBE", "PBEsol")}
for k, text in (("ref", r"513.0 to \SI{513.2}{K} for the reference"), ("PBE", r"513.1 to \SI{513.3}{K} for PBE"),
                ("PBEsol", r"516.4 to \SI{516.6}{K} for PBEsol")):
    h = [x["half"] for x in G[k]]
    for v in (min(h), max(h)):
        check(f"half-way {k}", f"{v:.1f}", text)
for k, text in (("mobility3", r"down to \SI{492.7}{K}"), ("no_excess_vacancies", r"up to \SI{531.9}{K}"),
                ("gamma1", r"no effect (\SI{512.7}{K})")):
    check(f"half-way {k}", f"{load(k)['half']:.1f}", text)
for k, text in (("ref", "11 to 16 precipitates dissolve in the reference"), ("PBE", "6 to 13 with PBE")):
    n = [x["dissolved"] for x in G[k]]
    check(f"dissolved {k}", f"{min(n)} to {max(n)}", text)
check("dissolved PBEsol", "one" if max(x["dissolved"] for x in G["PBEsol"]) == 1 else "?", "at most one with PBEsol")
check("runs", str(len(NAMES)), "16 runs in total")
low = {n: s[s[:, 0] < 601] for n, s in STEPS.items()}
m = [int(s[:, 4].sum()) for s in low.values()]
check("merged below 600 K", f"{min(m)} to {max(m)}", "38 to 50 of the 73 precipitates")
check("dissolved below 600 K", "none" if all(s[:, 3].sum() == 0 for s in low.values()) else "?", "and none dissolves")
A = {k: [x["surface"] for x in v] for k, v in G.items()}
for k, text in (("ref", r"9.7 to \SI{10.3}{\per\micro\metre} for the reference"), ("PBE", r"11.3 to \SI{11.7}{\per\micro\metre} for PBE"),
                ("PBEsol", r"16.2 to \SI{17.2}{\per\micro\metre} for PBEsol")):
    for v in (min(A[k]), max(A[k])):
        check(f"interface {k}", f"{v:.1f}", text)
M = {k: np.mean(v) for k, v in A.items()}
check("PBE more", f"{5 * round(20 * (M['PBE'] / M['ref'] - 1))}", r"about 15\,\% more interface than the reference")
check("PBEsol more", f"{100 * (M['PBEsol'] / M['ref'] - 1):.0f}", r"PBEsol about 68\,\% more")
check("PBEsol against PBE", f"{100 * (M['PBEsol'] / M['PBE'] - 1):.0f}", r"about 45\,\% more interface than PBE")
for k, text in (("PBE-lit", r"\SI{9.6}{\per\micro\metre} for PBE"), ("PBEsol-lit", r"\SI{13.3}{\per\micro\metre} for PBEsol"),
                ("PBEsol_mobility3", r"with PBEsol (\SI{16.7}"), ("mobility3", r"\SI{8.5}{\per\micro\metre} for the higher mobility"),
                ("no_excess_vacancies", r"\SI{10.5}{\per\micro\metre} without"), ("gamma1", r"\SI{11.0}{\per\micro\metre} for the lower")):
    check(f"interface {k}", f"{surface(k, 700):.1f}", text)
at500 = {k: float(np.interp(500, *history(k)[:2])) for k in ("ref", "PBEsol", "no_excess_vacancies")}
check("D ratio at 500 K", f"{at500['ref'] / at500['PBEsol']:.0f}", "44 times lower than in the reference")
check("D ratio, no vacancies", f"{10 * round(at500['ref'] / at500['no_excess_vacancies'] / 10)}", "about 390 times lower")
r = matrix_distance()
check("matrix distance, mean", f"{r.mean():.0f}", r"on average \SI{37}{nm}")
check("matrix distance, largest", f"{r.max():.0f}", r"at most \SI{115}{nm} from the nearest precipitate")
assert round(r.max()) == MATRIX_DISTANCE
lam = {(k, t): float(kinetic_length(k, float(t))) * 1e9 for k in ("ref", "PBE", "PBEsol", "no_excess_vacancies") for t in (500, 650)}
check("kinetic length ref 500 K", f"{lam['ref', 500] / 1e3:.0f}", r"$\Lambda$ is \SI{18}{\micro\metre} for the reference")
check("kinetic length PBE 500 K", f"{lam['PBE', 500] / 1e3:.1f}", r"\SI{6.7}{\micro\metre} for PBE and")
check("kinetic length PBEsol 500 K", f"{lam['PBEsol', 500] / 1e3:.2f}", r"\SI{0.42}{\micro\metre} for PBEsol")
check("kinetic length no vacancies", f"{lam['no_excess_vacancies', 500]:.0f}", r"its $\Lambda$ of \SI{48}{nm}")
check("kinetic length 650 K", f"{lam['ref', 650]:.0f}, {lam['PBE', 650]:.0f} and \\SI{{{lam['PBEsol', 650]:.1f}}}{{nm}}", r"$\Lambda$ is 136, 32 and \SI{2.4}{nm}")
t = np.linspace(410, 699, 2891)
for k, text in (("PBEsol", r"\SI{531}{K} with PBEsol"), ("PBE", r"\SI{604}{K} with PBE,")):
    check(f"below 115 nm {k}", f"{t[np.argmax(kinetic_length(k, t) < 115e-9)]:.0f}", text)
check("reference stays above", "above" if kinetic_length("ref", t).min() > 115e-9 else "?", "the reference stays above this value throughout")
f = {k: 100 * flatness(k, 510) for k in ("ref", "PBE", "PBEsol")}
check("flat matrix ref, PBE", f"{f['PBE']:.0f} to {f['ref']:.0f}", r"the ratio is 99 to 100\,\% for the reference and PBE")
check("flat matrix PBEsol", f"{f['PBEsol']:.0f}", r"but 78\,\% for PBEsol")
CONTROL = ROOT / "kks/runs/checks/channel735"
if (CONTROL / "cons_PBE" / "history.npz").exists():
    C = {k: load_run(f"../checks/channel735/{k}") for k in ("cons_ref", "cons_PBE", "cons_PBEsol", "flux_PBEsol")}
    check("correction as matrix thickness", f"{OFFSET:.0f}", r"\SI{36}{nm} of additional matrix")
    c = {k: v["half"] for k, v in C.items()}
    text = r"is \SI{%.1f}{K} for the reference, \SI{%.1f}{K} for PBE and \SI{%.1f}{K} for PBEsol. Coarsening" % (c["cons_ref"], c["cons_PBE"], c["cons_PBEsol"])
    check("control runs, half-way", text, text)
    c = {k: v["surface"] for k, v in C.items()}
    for k, text in (("ref", "from %.1f to \\SI{%.1f}{\\per\\micro\\metre} for the reference"), ("PBE", "from %.1f to \\SI{%.1f}{\\per\\micro\\metre} for PBE and"),
                    ("PBEsol", "from %.1f to \\SI{%.1f}{\\per\\micro\\metre} for PBEsol")):
        text %= (load(k)["surface"], c["cons_" + k])
        check(f"control runs, interface {k}", text, text)
    text = r"PBEsol then leaves %.0f\,\%% more interface than PBE instead of %.0f\,\%%, and %.0f\,\%% more than the reference instead of %.0f\,\%%" % tuple(
        100 * (v - 1) for v in (c["cons_PBEsol"] / c["cons_PBE"], load("PBEsol")["surface"] / load("PBE")["surface"],
                                c["cons_PBEsol"] / c["cons_ref"], load("PBEsol")["surface"] / load("ref")["surface"]))
    check("control runs, differences", text, text)
    gap = f"{100 * (c['cons_PBEsol'] / c['cons_PBE'] - 1):.0f}"
    check("control runs, abstract", gap, r"or 22\,\% when the thin-interface correction")
    check("control runs, conclusions", gap, r"without it, 22\,\% remain")
    rows, d = screening_all()
    q = np.vstack([rows[k] for k in CALIBRATED])
    q = q[q[:, 3] > 37]
    error = np.sqrt(np.mean(((q[:, 1] + OFFSET) / (q[:, 1] + OFFSET + d) - q[:, 2]) ** 2))
    check("screening, cases", {8: "eight"}.get(len(CALIBRATED), "?"), "collects this ratio for eight cases")
    check("screening, distance", f"{d:.0f}", r"$d=\SI{89}{nm}$, describes all cases")
    check("screening, deviation", f"{error:.3f}", "deviation of 0.014")
    check("screening, range of Lambda", "almost four" if 3.7 < np.log10(q[:, 1].max() / q[:, 1].min()) < 4 else "?", "over almost four orders of magnitude")
    check("screening, distance in the map", f"{region_gap():.0f}", r"\SI{96}{nm} measured in the initial map")
    control = np.vstack([rows[k] for k in CORRECTED])
    control = control[control[:, 3] > 37]
    error = np.sqrt(np.mean((control[:, 1] / (control[:, 1] + d) - control[:, 2]) ** 2))
    check("screening, control runs", "same" if error < 0.02 else f"? {error:.3f}", r"with $\delta=0$ and the same $d$")
    check("control run, matrix diffusion only", f"{c['flux_PBEsol']:.1f}", r"(\SI{12.8}{\per\micro\metre})")
    check("control runs, dissolved", {3: "Three"}.get(C["cons_PBEsol"]["dissolved"], "?"), "Three precipitates now dissolve with PBEsol")
    check("control runs, dissolved ref", str(C["cons_ref"]["dissolved"]), "against 12 in the reference")
else:
    print("--  control runs of the interface calibration not found; their numbers are not checked")
x, y = load("ref"), load("ref_half_step")
check("half step, temperature", f"{abs(x['half'] - y['half']):.1f}", r"changes $\Thalf$ by \SI{0.2}{K}")
delay = np.mean([q["half"] for q in G["PBEsol"]]) - np.mean([q["half"] for q in G["ref"]])
check("PBEsol delay, little more than 3 K", "3" if 3 <= delay < 3.6 else f"? {delay:.2f}", r"delayed by little more than \SI{3}{K}")
check("half step, matrix Si", f"{abs(x['X'] - y['X']).max():.3f}", r"at most 0.016~at.")
check("half step, interface", f"{100 * abs(y['surface'] / x['surface'] - 1):.0f}", r"\SI{700}{K} by 5\,\%")
print("\nall numbers agree" if not bad else f"\n{bad} problems")
sys.exit(bool(bad))
