"""Table of checks/channel.py runs: half-drop temperature, interface length per area at 600, 650, 700 K.   python checks/channel_compare.py folder ..."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from surface import specific_surface  # noqa: E402

for d in map(Path, sys.argv[1:]):
    h = np.load(d / "history.npz")
    keep = h["T"] > 405
    x, T = h["X_al_mean"][keep], h["T"][keep]
    maps = {float(np.load(f)["T_out"][-1]): f for f in (d / "saved_maps").glob("map*.npz")}
    s = [specific_surface(np.load(maps[min(maps, key=lambda q: abs(q - t))])["eta"][:, :, 0].astype(float)) for t in (500, 600, 650)]
    s.append(specific_surface(h["eta"][:, :, 0].astype(float)))
    print(f"{str(d)[-34:]:36s} T_1/2 {T[np.argmax(x < (x[0] + x.min()) / 2)]:6.1f} K   l at 500/600/650/700 K " + " ".join(f"{q:5.1f}" for q in s))
