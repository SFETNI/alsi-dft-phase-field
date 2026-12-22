"""How precipitates disappear between saved maps (10 K apart): dissolved or merged. python losses.py [folder]

A precipitate is a periodic region with eta > 0.5 and at least 12 grid points (as in analyse.py). Going from one map to the
next: no overlap with any later precipitate = dissolved; k precipitates whose largest overlap is with the same later
one = k - 1 merged; a later one without a parent = new (splitting or regrowth above the size limit). Reads only.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import label

SMALLEST = 12


def regions(eta):
    lab, n = label(eta > 0.5)
    parent = list(range(n + 1))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for a, b in list(zip(lab[0], lab[-1])) + list(zip(lab[:, 0], lab[:, -1])):
        if a and b:
            parent[root(a)] = root(b)
    lab = np.array([root(i) for i in range(n + 1)])[lab]
    size = np.bincount(lab.ravel(), minlength=n + 1)
    keep = (size >= SMALLEST) & (np.arange(n + 1) > 0)
    new = np.zeros(n + 1, int)
    new[keep] = np.arange(1, keep.sum() + 1)
    return new[lab], int(keep.sum())


def steps(folder):
    maps = [(float(m["T_out"][-1]), m["eta"][:, :, 0]) for m in map(np.load, (folder / "saved_maps").glob("map*.npz"))]
    h = np.load(folder / "history.npz")
    maps = sorted(maps, key=lambda q: q[0])
    if h["T"][-1] - maps[-1][0] > 0.5:
        maps.append((float(h["T"][-1]), h["eta"][:, :, 0]))
    before, n0 = regions(maps[0][1])
    out = []
    for T, eta in maps[1:]:
        after, n1 = regions(eta)
        over = np.zeros((n0 + 1, n1 + 1), int)
        np.add.at(over, (before.ravel(), after.ravel()), 1)
        over = over[1:, 1:]
        child = np.where(over.sum(1) > 0, over.argmax(1), -1)
        gone = int((child < 0).sum())
        used = len(set(child[child >= 0]))
        out.append((T, n0, n1, gone, n0 - gone - used, n1 - used))
        before, n0 = after, n1
    return np.array(out)


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "runs" / "full"
    print(f"{'':22s}{'400 to 600 K':>28s}{'600 to 700 K':>28s}")
    print(f"{'case':22s}" + f"{'dissolved':>12s}{'merged':>9s}{'new':>7s}" * 2)
    for d in sorted(p for p in root.iterdir() if (p / "history.npz").exists()):
        s = steps(d)
        assert (s[:, 1] - s[:, 3] - s[:, 4] + s[:, 5] == s[:, 2]).all()
        low = s[:, 0] < 601
        print(f"{d.name:22s}" + "".join(f"{q[:, 3].sum():12.0f}{q[:, 4].sum():9.0f}{q[:, 5].sum():7.0f}" for q in (s[low], s[~low])))


if __name__ == "__main__":
    main()
