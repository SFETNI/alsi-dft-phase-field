"""Step 2: vacancy and Si point-defect energies in fcc Al supercells, for one functional.

Supercells of n x n x n conventional cells (4 n^3 sites) at the step-1 lattice parameter, with the
step-1 cutoff, smearing and k-point density. Ionic positions are relaxed at fixed cell.

  E_f(V)       = E[Al_{N-1} V] - (N-1)/N E[Al_N]
  dE_sol(Si)   = E[Al_{N-1} Si] - (N-1)/N E[Al_N] - E[Si, diamond]/atom
  E_b(Si-V)    = E[Al_{N-2} Si V] + E[Al_N] - E[Al_{N-1} Si] - E[Al_{N-1} V]   (negative = attraction)

The Si-V pair puts the vacancy at the first-neighbour site. Results go to --root/summary.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from ase.build import bulk

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from alsi_dft import qe  # noqa: E402

FORC_CONV_THR = 5e-4   # Ry/bohr, about 0.013 eV/A
ETOT_CONV_THR = 1e-5   # Ry


def kmesh(atoms, n_prim: int, a: float) -> tuple[int, int, int]:
    """Mesh with the k-point spacing of an n_prim^3 mesh on the primitive fcc cell."""
    prim = bulk("Al", "fcc", a=a)
    dk = np.linalg.norm(prim.cell.reciprocal()[0]) / n_prim
    return tuple(max(1, math.ceil(np.linalg.norm(b) / dk - 1e-6)) for b in atoms.cell.reciprocal())


def nearest_neighbour(atoms, index: int) -> int:
    d = atoms.get_distances(index, range(len(atoms)), mic=True)
    d[index] = np.inf
    return int(np.argmin(d))


def configurations(a: float, n: int) -> dict:
    perfect = bulk("Al", "fcc", a=a, cubic=True).repeat((n, n, n))
    vac = perfect.copy(); del vac[0]
    si = perfect.copy(); si[0].symbol = "Si"
    pair = perfect.copy(); pair[0].symbol = "Si"; del pair[nearest_neighbour(perfect, 0)]
    return {"perfect": (perfect, "scf"), "vacancy": (vac, "relax"),
            "si_sub": (si, "relax"), "si_vac_1nn": (pair, "relax")}


def energy(atoms, directory, settings, pseudo_dir, calculation, dry_run):
    qe.write_input(atoms, directory, settings, pseudo_dir, calculation=calculation)
    if dry_run:
        return float("nan")
    qe.run(directory)
    return qe.read_result(directory)["energy_eV"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--pseudo-dir", type=Path, required=True)
    p.add_argument("--step1", type=Path, required=True, help="step-1 summary.json")
    p.add_argument("--functional", choices=("PBE", "PBEsol"), required=True)
    p.add_argument("--sizes", type=int, nargs="+", default=[3, 4])
    p.add_argument("--ecut-check", type=float, default=40.0,
                   help="repeat the smallest supercell at this cutoff (0 = skip)")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    step1 = json.loads(args.step1.read_text())
    f = args.functional
    a_al = step1["eos"][f"{f}_Al"]["a0_A"]
    a_si = step1["eos"][f"{f}_Si"]["a0_A"]
    ecut, n_prim = step1["ecutwfc_Ry"], step1["chosen"]["kpts_primitive_fcc"]
    degauss = step1["chosen"]["degauss_Ry"]
    root = args.root / f
    extra = {"ions": {}, "control": {"forc_conv_thr": FORC_CONV_THR, "etot_conv_thr": ETOT_CONV_THR,
                                     "nstep": 100}}

    si_ref = bulk("Si", "diamond", a=a_si)
    s_si = qe.Settings(functional=f, ecutwfc=ecut, kpts=(n_prim,) * 3, occupations="fixed")
    e_si = energy(si_ref, root / "ref_si_diamond", s_si, args.pseudo_dir, "scf", args.dry_run) / 2

    runs = [(n, ecut) for n in args.sizes]
    if args.ecut_check:
        runs.append((min(args.sizes), args.ecut_check))
    summary = {"functional": f, "a_Al_A": a_al, "a_Si_A": a_si, "E_Si_diamond_eV_per_atom": e_si,
               "forc_conv_thr_Ry_bohr": FORC_CONV_THR, "results": []}
    for n, ec in runs:
        confs = configurations(a_al, n)
        k = kmesh(confs["perfect"][0], n_prim, a_al)
        s = qe.Settings(functional=f, ecutwfc=ec, kpts=k, degauss=degauss, extra=extra)
        e = {name: energy(at, root / f"n{n}_ec{ec:g}" / name, s, args.pseudo_dir, calc, args.dry_run)
             for name, (at, calc) in confs.items()}
        sites = len(confs["perfect"][0])
        ef_v = e["vacancy"] - (sites - 1) / sites * e["perfect"]
        sol_si = e["si_sub"] - (sites - 1) / sites * e["perfect"] - e_si
        eb = e["si_vac_1nn"] + e["perfect"] - e["si_sub"] - e["vacancy"]
        summary["results"].append({"supercell": f"{n}x{n}x{n} conventional", "sites": sites,
                                   "ecutwfc_Ry": ec, "kpts": list(k), "energies_eV": e,
                                   "E_f_vacancy_eV": ef_v, "dE_sol_Si_eV": sol_si,
                                   "E_b_Si_V_1nn_eV": eb})
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
