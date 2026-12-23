"""Interface resistance as a length of matrix: Lambda = Vm D / (f_L M A2 dX^2), A2 = second derivative of the matrix free energy, dX = 1 - X_eq.

Diffusion matters where Lambda is not large against the distance Si has to travel. Compared with the maps: share of the matrix
supersaturation that is still there next to the precipitates, (X_near - X_eq) / (X_far - X_eq); 1 means a flat matrix (interface limited).
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "model"), str(HERE.parent / "paper")]
from make_figures import ALPHA, LAMBDA, TAB, history, kinetic_length  # noqa: E402


def maps(run):
    d = HERE / "runs" / "full" / run / "saved_maps"
    return {float(np.load(f)["T_out"][-1]): f for f in d.glob("map*.npz")}


def distance(eta):
    pad = 300                                                  # 150 nm of periodic surroundings, more than the largest distance
    d = distance_transform_edt(np.pad(eta < 0.5, pad, mode="wrap"))[pad:-pad, pad:-pad] * 0.5
    assert d.max() < 150
    return d


def matrix_distance(run="ref", T=400):
    """Distance (nm) of every matrix point to the nearest precipitate."""
    m = maps(run)
    eta = np.load(m[min(m, key=lambda q: abs(q - T))])["eta"][:, :, 0]
    return distance(eta)[eta < 0.05]


def flatness(run, T):
    """(X_near - X_eq) / (X_far - X_eq): matrix within 5 nm of a precipitate against the farthest fifth of the distance range."""
    m = maps(run)
    f = np.load(m[min(m, key=lambda q: abs(q - T))])
    eta, X = f["eta"][:, :, 0], f["X"][:, :, 0]
    r, xe = distance(eta), TAB.at(T, "X_Si_fcc")
    return (X[(eta < 0.02) & (r < 5)].mean() - xe) / (X[r > 0.8 * r.max()].mean() - xe)


def region_gap(run="ref", T=400):
    """Mean distance (nm) between the two regions compared in flatness()."""
    m = maps(run)
    eta = np.load(m[min(m, key=lambda q: abs(q - T))])["eta"][:, :, 0]
    r = distance(eta)
    return r[r > 0.8 * r.max()].mean() - r[(eta < 0.02) & (r < 5)].mean()


OFFSET = 19 / 30 * LAMBDA / ALPHA / 0.01 * 1e9                  # nm of matrix added by the calibrated form of L
CONTROL = "../checks/channel735/cons_"
CALIBRATED = ("ref", "PBE", "PBEsol", "PBE-lit", "PBEsol-lit", "mobility3", "PBEsol_mobility3", "no_excess_vacancies")
CORRECTED = tuple(CONTROL + k for k in ("ref", "PBE", "PBEsol"))


def screening(run):
    """Rows T, Lambda (nm), flatness, diffusion distance sqrt(int D dt) (nm), 430 to 550 K, while 20 % of the initial supersaturation is left."""
    h = np.load(HERE / "runs" / "full" / run / "history.npz")
    T, D, X = h["T"], h["D"], h["X_al_mean"]
    left = X - TAB.at(T, "X_Si_fcc")
    left = left / left[np.argmax(T > 405)]
    way = np.sqrt(np.concatenate([[0], np.cumsum((D[1:] + D[:-1]) / 2 * np.diff(T) * 3)])) * 1e9      # 20 K/min: 3 s per K
    return np.array([(t, float(kinetic_length(run, t, 3 if "mobility3" in run else 1)) * 1e9, flatness(run, t), np.interp(t, T, way))
                     for t in np.arange(430.0, 551, 10) if np.interp(t, T, left) > 0.2])


def screening_all():
    """{run: rows} and the distance d (nm) that fits flatness = (Lambda + OFFSET) / (Lambda + OFFSET + d) in the calibrated runs.
    Points where Si has diffused less than the mean matrix distance (37 nm) are left out of the fit."""
    with ThreadPoolExecutor(4) as pool:
        rows = dict(zip(CALIBRATED + CORRECTED, pool.map(screening, CALIBRATED + CORRECTED)))
    q = np.vstack([rows[k] for k in CALIBRATED])
    q = q[q[:, 3] > 37]
    ds = np.arange(20, 200, 0.5)
    d = ds[np.argmin([np.sum(((q[:, 1] + OFFSET) / (q[:, 1] + OFFSET + x) - q[:, 2]) ** 2) for x in ds])]
    return rows, float(d)


if __name__ == "__main__":
    allrows, d = screening_all()
    print(f"fitted distance d = {d:.1f} nm")
    for k, q in allrows.items():
        off = 0 if k in CORRECTED else OFFSET
        e = (q[:, 1] + off) / (q[:, 1] + off + d) - q[:, 2]
        use = q[:, 3] > 37
        print(f"{k.split('/')[-1]:20s} points {use.sum():2d} of {len(q):2d}, curve minus map: rms {np.sqrt(np.mean(e[use] ** 2)):.3f}, largest {abs(e[use]).max():.3f}"
              f"; with the other form of the curve rms {np.sqrt(np.mean(((q[use, 1] + OFFSET - off) / (q[use, 1] + OFFSET - off + d) - q[use, 2]) ** 2)):.3f}")
    print("fixed length of the correction, (19/30) lambda / (alpha f_L):", 19 / 30 * LAMBDA / ALPHA / 0.01 * 1e9, "nm")
    r = matrix_distance()
    print(f"distance to the nearest precipitate at 400 K: mean {r.mean():.0f}, max {r.max():.0f} nm")
    for run in ("ref", "PBE", "PBEsol", "PBE-lit", "PBEsol-lit", "mobility3", "no_excess_vacancies"):
        lam = {T: float(kinetic_length(run, T, 3 if run == "mobility3" else 1)) * 1e9 for T in (450, 500, 550, 600, 650, 699)}
        print(f"{run:20s} Lambda (nm) " + " ".join(f"{T}:{v:.3g}" for T, v in lam.items()) + " | near/far " + " ".join(f"{T}:{flatness(run, T):.2f}" for T in (470, 490, 510)))
