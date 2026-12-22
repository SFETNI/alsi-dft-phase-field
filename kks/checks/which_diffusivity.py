"""Which Si diffusivity did the archived KKS runs use? python checks/which_diffusivity.py <KKS repository>   Reads only.

The code sets its first physical step to dt = N dx^2 / D(T_start), with a fixed whole number N (dtime_s) and D including the
excess vacancies. The stored times therefore reveal D at the start temperature. Two start temperatures (400 and 438 K) test both
D0 and Q: only the right pair gives a whole N in all runs.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from pf_kks import kinetics  # noqa: E402

R, DX = 8.314472, 0.5e-9
SETS = {"model tables": (2.7169499347287478e-05, 118182.56191977269), "article text": (3.66e-6, 110958.0),
        "article text, 111 kJ/mol": (3.66e-6, 111000.0)}

print(f"{'run':28s}{'grid':>6s}{'T0 (K)':>8s}{'first step (s)':>16s}   N from " + ", ".join(SETS))
for f in sorted((Path(sys.argv[1]) / "data" / "histories").glob("*.npz")):
    h = np.load(f)
    T, dt = float(h["T_out"][0]), float(h["time_out"][1])
    excess = kinetics.quenched_vacancy_fraction(850) / kinetics.equilibrium_vacancy_fraction(T)
    N = [dt * excess * D0 * np.exp(-Q / (R * T)) / DX ** 2 for D0, Q in SETS.values()]
    print(f"{f.stem:28s}{int(h['grid_shape'][0]):6d}{T:8.0f}{dt:16.8f}   " + "  ".join(f"{n:10.4f}" for n in N))
