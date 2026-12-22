"""Compare KKS cases at equal temperature: python analyse.py runs/pilot [--ref ref] [--temps 500 550 600 650 700]

From the saved maps (nearest to each temperature): matrix Si (eta < 0.05), area fraction with eta > 0.5, number of
precipitates (periodic cell, at least 12 grid points) and their mean equivalent radius. Reads only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label


def particles(eta, dx, smallest=12):
    s = eta > 0.5
    lab, n = label(s)
    parent = list(range(n + 1))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for a, b in list(zip(lab[0], lab[-1])) + list(zip(lab[:, 0], lab[:, -1])):
        if a and b:
            parent[root(a)] = root(b)
    area = np.bincount([root(i) for i in range(n + 1)], np.bincount(lab.ravel(), minlength=n + 1), n + 1)[1:]
    area = area[area >= smallest]
    return len(area), float(np.sqrt(area / np.pi).mean() * dx * 1e9) if len(area) else 0.0, float(s.mean())


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder", type=Path)
    a.add_argument("--temps", type=float, nargs="+", default=[450, 500, 550, 600, 650, 700])
    o = a.parse_args()
    table = {}
    for d in sorted(p for p in o.folder.iterdir() if (p / "saved_maps").is_dir()):
        rows = []
        for f in (d / "saved_maps").glob("map*.npz"):
            m = np.load(f)
            rows.append((float(m["T_out"][-1]), m["eta"][:, :, 0], m["X"][:, :, 0]))
        if (d / "history.npz").exists():
            h = np.load(d / "history.npz")
            rows.append((float(h["T"][-1]), h["eta"][:, :, 0], h["X"][:, :, 0]))
        rows.sort(key=lambda r: r[0])
        table[d.name] = []
        print(f"\n{d.name}\n  T (K)  matrix Si  fraction  number  radius (nm)  eta max")
        for T in o.temps:
            if not rows:
                break
            t, eta, X = min(rows, key=lambda r: abs(r[0] - T))
            if abs(t - T) > 15:
                continue
            n, r, frac = particles(eta, 0.5e-9)
            table[d.name].append([t, float(X[eta < 0.05].mean()), frac, n, r])
            print(f"  {t:5.1f}  {table[d.name][-1][1]:9.5f}  {frac:8.4f}  {n:6d}  {r:11.2f}  {eta.max():.3f}")
    (o.folder / "comparison.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
