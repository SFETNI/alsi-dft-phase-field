"""Interface length per area (1/um) = mean of |grad eta| at 600 and 700 K, for every run. A coarsening measure without counting."""
from pathlib import Path

import numpy as np

RUNS, DX = Path(__file__).resolve().parent / "runs" / "full", 0.5e-9


def specific_surface(eta):
    gx, gy = ((np.roll(eta, -1, i) - np.roll(eta, 1, i)) / (2 * DX) for i in (0, 1))
    return float(np.hypot(gx, gy).mean()) * 1e-6


def at(run, T):
    d = RUNS / run
    if T == 700:
        return specific_surface(np.load(d / "history.npz")["eta"][:, :, 0].astype(float))
    maps = {float(np.load(f)["T_out"][-1]): f for f in (d / "saved_maps").glob("map*.npz")}
    return specific_surface(np.load(maps[min(maps, key=lambda q: abs(q - T))])["eta"][:, :, 0].astype(float))


if __name__ == "__main__":
    r = np.hypot(*np.meshgrid(*(2 * [np.arange(400) - 200.0])))      # check: a disc of radius 80 cells
    disc = 1 / (1 + np.exp(-2.2 * (80 - r) / 2.5))
    print("disc, ratio to 2 pi r / area:", specific_surface(disc) / (2 * np.pi * 80 / 400 ** 2 / DX * 1e-6))
    for d in sorted(p for p in RUNS.iterdir() if (p / "history.npz").exists()):
        s = [at(d.name, T) for T in (400, 600, 700)]
        print(f"{d.name:22s} 400 K {s[0]:6.1f}   600 K {s[1]:6.1f}   700 K {s[2]:6.1f}   700/600 {s[2] / s[1]:.2f}")
