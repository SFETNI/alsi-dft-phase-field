"""Small real neb.x test of our own driver: vacancy hop in a 31-atom Al cell with loose settings.

Checks what a stand-in cannot: that neb.x 7.3.1 accepts our input, that an interrupted run continues from its
path, that neb.out and neb.path are read, and that the result has the symmetry of the jump (equal forward and
reverse barrier, saddle half-way). The barrier itself is not converged and must not be used.

$NEB_SHORT is the command of the first, interrupted run; $NEB_COMMAND the full one.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from alsi_dft import neb, qe  # noqa: E402

_spec = importlib.util.spec_from_file_location("step3", Path(__file__).with_name("03_neb.py"))
step3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step3)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--pseudo-dir", type=Path, required=True)
    p.add_argument("--a", type=float, default=4.039)
    p.add_argument("--functional", choices=("PBE", "PBEsol"), default="PBE")
    args = p.parse_args()

    initial, final, info = step3.endpoints(args.a, 2, "w0")
    settings = qe.Settings(functional=args.functional, ecutwfc=20.0, kpts=(2, 2, 2), degauss=0.02, conv_thr=1e-8)
    d = args.root / "w0"
    neb.write_input(initial, final, d, settings, args.pseudo_dir, nimages=5, path_thr=0.10, nstep_path=60)
    if os.environ.get("NEB_SHORT"):
        try:
            neb.run(d, os.environ["NEB_SHORT"])
            print("note: the short run already converged, so the restart was not tested")
        except RuntimeError:
            complete = (d / "neb.path").exists()
            print(f"first run interrupted as planned, neb.path present: {complete}", flush=True)
    neb.run(d)
    r = neb.read_result(d)
    top = neb.highest_image(d, initial)
    m = info["mover_index"]
    hop = final.positions[m] - initial.positions[m]
    where = float((top.positions[m] - initial.positions[m]) @ hop / (hop @ hop))
    checks = {
        "converged": r["converged"],
        "restarted": (d / "neb_restart.in").exists(),
        "equal_barriers": abs(r["barrier_forward_eV"] - r["barrier_reverse_eV"]) < 0.01,
        "saddle_half_way": abs(where - 0.5) < 0.02,
        "positive_barrier": 0.1 < r["barrier_forward_eV"] < 2.0,
        "matches_printed_value": abs(r["barrier_forward_eV"] - r["printed_activation_forward_eV"]) < 1e-4}
    print(json.dumps({"result": r, "saddle_fraction_of_hop": where, "checks": checks}, indent=2))
    ok = all(checks.values())
    print("SMOKE TEST", "PASSED" if ok else "NOT PASSED: " + ", ".join(k for k, v in checks.items() if not v))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
