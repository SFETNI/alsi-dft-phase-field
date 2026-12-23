"""Through which term does the diffusivity act on the microstructure?   python checks/channel.py --channel ... --out ... [run_case options]

The Si diffusivity enters the model twice: in the Cahn-Hilliard flux and in the Allen-Cahn coefficient
    L = f_L sigma / kappa^2 / (1/M + R_D),   R_D = kappa xi / (D sqrt(2 W)).
R_D is the thin-interface correction of Kim, Kim and Suzuki. With f_L = 1 it cancels the error of the diffuse interface and the interface moves
with mobility M; with f_L = 0.01 the interface has the resistance (1/M + R_D)/f_L - R_D, so that 99 R_D remain.

--channel L:ref       L with the diffusivity of the finished run runs/full/ref, flux with the one chosen by --diffusion
--channel consistent  L = sigma / kappa^2 / (1/(f_L M) + R_D): the same calibrated mobility f_L M, correction not amplified
D(T) of a finished run can be reused because it depends on the schedule only. kks/model and runs/full are not changed.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE / "model")]
import run_case  # noqa: E402
from pf_kks import kinetics  # noqa: E402

i = sys.argv.index("--channel")
channel = sys.argv[i + 1]
del sys.argv[i:i + 2]
F_L, state = 0.01, {}
original, diffusivity = kinetics.allen_cahn_coefficient, kinetics.si_diffusivity


def record(T, *a):
    state["T"] = T
    return diffusivity(T, *a)


kinetics.si_diffusivity = record
if channel == "consistent":
    kinetics.allen_cahn_coefficient = lambda s, k2, w, M, *a: original(s, k2, w, F_L * M, *a) / F_L
elif channel.startswith("L:"):
    h = np.load(HERE / "runs" / "full" / channel[2:] / "history.npz")
    T_run, lnD = h["T"], np.log(h["D"])
    kinetics.allen_cahn_coefficient = lambda s, k2, w, M, D, *a: original(s, k2, w, M, np.exp(np.interp(state["T"], T_run, lnD)), *a)
elif channel != "none":
    raise SystemExit("unknown channel")
raise SystemExit(run_case.main())
