"""Step 2c: k-mesh check of the 108-site defect energies by single SCF runs at fixed geometry.

  k8_geo6  8x8x8 mesh on the geometries relaxed with 6x6x6: is 6x6x6 converged?
  k6_geo4  6x6x6 mesh on the geometries relaxed with 4x4x4: compared with the full 6x6x6 relaxation, this
           tells whether 4x4x4 geometries with 6x6x6 energies are good enough (the cheap route for step 3).

The Si reference (E_Si_diamond) is taken from the 6x6x6 summary. Energy definitions as in 02_point_defects.py.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from alsi_dft import qe  # noqa: E402

_spec = importlib.util.spec_from_file_location("step2", Path(__file__).with_name("02_point_defects.py"))
step2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step2)

KEYS = ("E_f_vacancy_eV", "dE_sol_Si_eV", "E_b_Si_V_1nn_eV")


def defect_energies(e: dict, sites: int, e_si: float) -> dict:
    bulk = (sites - 1) / sites * e["perfect"]
    return dict(zip(KEYS, (e["vacancy"] - bulk, e["si_sub"] - bulk - e_si,
                           e["si_vac_1nn"] + e["perfect"] - e["si_sub"] - e["vacancy"])))


def entry(summary: dict, kpts: int) -> dict:
    found = [r for r in summary["results"]
             if r["sites"] == 108 and r["ecutwfc_Ry"] == 30.0 and r["kpts"] == [kpts] * 3]
    if len(found) != 1:
        raise SystemExit(f"expected one 108-site, 30 Ry result at {kpts}x{kpts}x{kpts}, found {len(found)}")
    return found[0]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--pseudo-dir", type=Path, required=True)
    p.add_argument("--k4", type=Path, required=True, help="step-2 directory with summary.json and n3_ec30 (4x4x4)")
    p.add_argument("--k6", type=Path, required=True, help="the same from the 6x6x6 run")
    p.add_argument("--functional", default="PBE")
    p.add_argument("--degauss", type=float, default=0.02)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    s4, s6 = (json.loads((d / "summary.json").read_text()) for d in (args.k4, args.k6))
    r4, r6 = entry(s4, 4), entry(s6, 6)
    confs = step2.configurations(s6["a_Al_A"], 3)
    e_si = s6["E_Si_diamond_eV_per_atom"]
    root = args.root / args.functional
    results = {"4x4x4 relaxed": {k: r4[k] for k in KEYS}, "6x6x6 relaxed": {k: r6[k] for k in KEYS}}
    energies = {}
    # the short set first: it already answers one question if the job stops early
    for label, name, k, source, known in (
            ("6x6x6 at 4x4x4 geometry", "k6_geo4", 6, args.k4, {"perfect": r6["energies_eV"]["perfect"]}),
            ("8x8x8 at 6x6x6 geometry", "k8_geo6", 8, args.k6, {})):
        settings = qe.Settings(functional=args.functional, ecutwfc=30.0, kpts=(k,) * 3, degauss=args.degauss,
                               extra={"control": {"tstress": False}})
        e = dict(known)
        for conf, (ideal, _) in confs.items():
            if conf in e:
                continue
            atoms = ideal if conf == "perfect" else qe.read_positions(source / "n3_ec30" / conf, ideal)
            d = root / name / conf
            qe.write_input(atoms, d, settings, args.pseudo_dir)
            if not args.dry_run:
                qe.run(d)
                e[conf] = qe.read_result(d)["energy_eV"]
        if args.dry_run:
            continue
        energies[label] = e
        results[label] = defect_energies(e, 108, e_si)
        summary = {"functional": args.functional, "sites": 108, "ecutwfc_Ry": 30.0, "results": results,
                   "energies_eV": energies}
        (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for lab, r in results.items():
            print(f"{lab:26s}" + "".join(f"  {key} {r[key]:9.4f}" for key in KEYS), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
