"""Step 1: plane-wave cutoff, k-point and smearing convergence for fcc Al, then equations of state of
fcc Al and diamond Si for PBE and PBEsol.

Every calculation lives in its own directory under --root with pw.in, pw.out and settings.json;
a rerun skips finished calculations. The summary is written to --root/summary.json.

Criterion: total energy per atom within --tol-mev (default 1 meV/atom) of the most converged value.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from ase import units
from ase.build import bulk
from ase.eos import EquationOfState

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from alsi_dft import qe  # noqa: E402

A_AL, A_SI = 4.04, 5.43  # starting lattice parameters (A); only the centre of the E-V scan


def energy_per_atom(atoms, directory, settings, pseudo_dir, dry_run):
    qe.write_input(atoms, directory, settings, pseudo_dir)
    if dry_run:
        return float("nan")
    qe.run(directory)
    result = qe.read_result(directory)
    return result["energy_eV"] / result["natoms"]


def first_converged(values: dict, tol_ev: float):
    """Smallest key whose value, and every larger key's value, is within tol of the largest key's."""
    keys = sorted(values)
    ref = values[keys[-1]]
    for i, key in enumerate(keys):
        if all(abs(values[k] - ref) <= tol_ev for k in keys[i:]):
            return key
    return keys[-1]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--pseudo-dir", type=Path, required=True)
    p.add_argument("--tol-mev", type=float, default=1.0)
    p.add_argument("--dry-run", action="store_true", help="write inputs only")
    args = p.parse_args()
    tol = args.tol_mev / 1000.0
    root = args.root
    summary: dict = {"tolerance_meV_per_atom": args.tol_mev}

    # A. cutoff, PBE, fcc Al primitive cell, dense k mesh
    al = bulk("Al", "fcc", a=A_AL)
    table = qe.sssp_table(args.pseudo_dir, "PBE")
    rec = max(float(table[e]["cutoff_wfc"]) for e in ("Al", "Si"))
    cutoffs = [rec + 5.0 * i for i in range(-2, 7)]
    e_cut = {}
    for ec in cutoffs:
        s = qe.Settings(functional="PBE", ecutwfc=ec, kpts=(20, 20, 20))
        e_cut[ec] = energy_per_atom(al, root / "A_ecut" / f"ec{ec:g}", s, args.pseudo_dir, args.dry_run)
    summary["ecut_scan_eV_per_atom"] = {f"{k:g}": v for k, v in e_cut.items()}
    ecut = rec if args.dry_run else first_converged(e_cut, tol)
    ecut = max(ecut, rec)  # never below the SSSP recommendation for Al and Si
    summary["ecutwfc_Ry"] = ecut

    # B. k mesh for three smearing widths
    meshes = [8, 12, 16, 20, 24, 28]
    e_k: dict = {}
    chosen_k: dict = {}
    for degauss in (0.01, 0.02, 0.03):
        e_k[degauss] = {}
        for n in meshes:
            s = qe.Settings(functional="PBE", ecutwfc=ecut, kpts=(n, n, n), degauss=degauss)
            e_k[degauss][n] = energy_per_atom(al, root / "B_kpts" / f"dg{degauss:g}_k{n}", s,
                                              args.pseudo_dir, args.dry_run)
        chosen_k[degauss] = meshes[-1] if args.dry_run else first_converged(e_k[degauss], tol)
    summary["kpts_scan_eV_per_atom"] = {f"{d:g}": {str(n): v for n, v in r.items()} for d, r in e_k.items()}
    summary["kpts_converged_per_degauss"] = {f"{d:g}": n for d, n in chosen_k.items()}
    degauss = 0.02
    nk = chosen_k[degauss]
    summary["chosen"] = {"degauss_Ry": degauss, "kpts_primitive_fcc": nk,
                         "kspacing_note": "use the same k-point density for supercells"}

    # C. equations of state
    eos = {}
    for functional in ("PBE", "PBEsol"):
        for name, a0, structure in (("Al", A_AL, "fcc"), ("Si", A_SI, "diamond")):
            volumes, energies = [], []
            for f in np.linspace(0.97, 1.03, 7):
                atoms = bulk(name, structure, a=a0 * f)
                # bulk Si is a semiconductor: fixed occupations (smearing in the gap does not converge)
                s = qe.Settings(functional=functional, ecutwfc=ecut, kpts=(nk, nk, nk), degauss=degauss,
                                occupations="fixed" if name == "Si" else "smearing")
                e = energy_per_atom(atoms, root / "C_eos" / functional / name / f"f{f:.3f}", s,
                                    args.pseudo_dir, args.dry_run)
                volumes.append(atoms.get_volume() / len(atoms))
                energies.append(e)
            if args.dry_run:
                continue
            fit = EquationOfState(volumes, energies, eos="birchmurnaghan")
            v0, e0, b0 = fit.fit()
            factor = 4.0 if structure == "fcc" else 8.0  # atoms per conventional cubic cell
            eos[f"{functional}_{name}"] = {"a0_A": float((factor * v0) ** (1 / 3)),
                                           "E0_eV_per_atom": float(e0),
                                           "B0_GPa": float(b0 / units.GPa)}
    summary["eos"] = eos

    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
