"""python compare.py <run A> <run B>: largest differences of history and final fields (A and B have the same steps)."""
import sys
import numpy as np
a, b = (np.load(p + "/history.npz") for p in sys.argv[1:3])
n = min(len(a["T"]), len(b["T"]))
print(sys.argv[1].split("/")[-1], "steps", len(a["T"]), len(b["T"]),
      " ".join(f"{k} {np.nanmax(np.abs(a[k][:n] - b[k][:n])):.1e}" for k in ("T", "eta_mean", "X_al_mean")),
      f"final eta {np.abs(a['eta'] - b['eta']).max():.1e} X {np.abs(a['X'] - b['X']).max():.1e}")
