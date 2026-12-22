"""Step 3: vacancy jump barriers around a Si solute in fcc Al, then D_Si(T) from the five-frequency model.

Supercell of n x n x n conventional cells (4 n^3 sites, default n = 3) at the step-1 lattice parameter,
with the step-1 cutoff and smearing and the step-2 k-point density. The Si atom sits on the lattice site
closest to the cell centre (S); the vacancy starts at the first neighbour V = S + a/2 (1,1,0).

Jumps (atom on site X moves into V; offsets of X from S in units of a/2):
  w0      pure Al, X = S                     (no Si in the cell)
  w1      X = S + (1,0,1)                    vacancy 1NN -> 1NN of Si (rotation)
  w2      X = S (the Si atom)                Si-vacancy exchange
  w3_2nn  X = S + (2,0,0)   vacancy 1NN -> 2NN   (2 of the 7 dissociative jumps from V)
  w3_3nn  X = S + (2,1,1)   vacancy 1NN -> 3NN   (4 of 7)
  w3_4nn  X = S + (2,2,0)   vacancy 1NN -> 4NN   (1 of 7)
The three w3 paths are all the dissociative jumps from a 1NN site; the reverse barrier of each is w4 for
that shell. Endpoints are relaxed at fixed cell (step-2 thresholds), the shared initial state of w1-w3
is relaxed once.

Two methods (--method auto):
  w0, w1, w2  The two ends of the path are mirror images, so the middle of the path is a symmetric
              configuration: the mover half-way between the two sites (w0, w2: site symmetry mmm) or on the
              mirror plane that swaps the two sites (w1). One relaxation that keeps this symmetry gives the
              saddle, if the energy along the path has a single maximum. Two checks follow: the relaxed
              mover is still on the symmetric position, and one SCF with the mover displaced along the jump
              direction must push it away from the saddle (negative curvature). A barrier that fails a
              check is reported but not used.
  w3          Climbing-image NEB. Its path has two different ends, so no symmetry fixes the saddle.
--method neb uses the NEB for w0, w1, w2 as well (independent cross-check of the symmetric saddle).

Final energies (stage dense): the 4x4x4 mesh gives good geometries (step 2c: energies at the geometries of the
two meshes agree within 1 meV) but not converged energies, so one SCF on a denser mesh (--kpts-dense, default
8x8x8) is run at each fixed 4x4x4 geometry: endpoints, verified symmetric saddles, the highest image of each
NEB, and the perfect and Si-substituted cells. E_f, E_b and all barriers then come from the same mesh.
--ef-kpts repeats the perfect and vacancy cells on further meshes to show the k-point error of E_f.

Stages: endpoints (relaxations), saddle (w0, w1, w2 saddles and their check), neb (needs relaxed endpoints,
never relaxes), dense (needs the other runs), all, collect (reads finished runs only, writes nothing else). Every stage ends by writing
--root/<F>/n<n>/summary.json, and diffusion.json: from the dense energies when they are complete, otherwise
not at all; diffusion_relax_mesh.json is the same analysis with the relaxation mesh and the step-2 summary.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
from ase.build import bulk
from ase.geometry import find_mic

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from alsi_dft import diffusion, neb, qe  # noqa: E402

_spec = importlib.util.spec_from_file_location("step2", Path(__file__).with_name("02_point_defects.py"))
step2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(step2)

VACANCY = (1, 1, 0)   # V - S in units of a/2
SYMMETRIC = {"w0": 8, "w1": 2, "w2": 8}   # symmetry operations at the saddle of the symmetric jumps
CHECK_STEP = 0.10     # A, displacement of the mover along the jump in the curvature check
ON_SITE_TOL = 0.005   # A, largest allowed drift of the relaxed mover off the symmetric position
# name: (Si in the cell, X - S in units of a/2, Si-vacancy shell after the jump)
JUMPS = {
    "w0": (False, (0, 0, 0), None),
    "w1": (True, (1, 0, 1), 1),
    "w2": (True, (0, 0, 0), 1),
    "w3_2nn": (True, (2, 0, 0), 2),
    "w3_3nn": (True, (2, 1, 1), 3),
    "w3_4nn": (True, (2, 2, 0), 4),
}


def lattice(a: float, n: int):
    return bulk("Al", "fcc", a=a, cubic=True).repeat((n, n, n))


def site_index(perfect, position) -> int:
    d = find_mic(perfect.positions - np.asarray(position), perfect.cell, pbc=True)[1]
    i = int(np.argmin(d))
    if d[i] > 1e-6:
        raise ValueError("position is not a lattice site")
    return i


def centre_site(perfect) -> int:
    d = np.linalg.norm(perfect.positions - perfect.cell.array.sum(axis=0) / 2, axis=1)
    return int(np.argmin(d))


def endpoints(a: float, n: int, jump: str):
    """Initial and final Atoms of one jump (same atom order) and a record of the sites used."""
    solute, offset, shell = JUMPS[jump]
    perfect = lattice(a, n)
    s = centre_site(perfect)
    origin = perfect.positions[s]
    v = site_index(perfect, origin + a / 2 * np.array(VACANCY))
    x = site_index(perfect, origin + a / 2 * np.array(offset))
    keep = [i for i in range(len(perfect)) if i != v]
    initial = perfect[keep]
    if solute:
        initial[keep.index(s)].symbol = "Si"
    mover = keep.index(x)
    final = initial.copy()
    step = find_mic(perfect.positions[v] - perfect.positions[x], perfect.cell, pbc=True)[0]
    final.positions[mover] = perfect.positions[x] + step
    info = {"initial": "si_v_1nn" if solute else "pure_vacancy", "final": f"{jump}_final",
            "mover_index": mover, "mover": initial[mover].symbol, "si_site": s if solute else None,
            "si_site_index": keep.index(s) if solute else None,
            "vacancy_site_initial": v, "vacancy_site_final": x, "shell_after": shell}
    return initial, final, info


def saddle_guess(a: float, n: int, jump: str):
    """Symmetric mid-point of a w0, w1 or w2 jump: Atoms, unit vector along the jump, record.

    The symmetry centre (w0, w2: the mid-point itself; w1: the Si site, which lies on the mirror plane) is
    put at the origin, so that every symmetry operation is a pure point operation and none is lost to the
    FFT grid.
    """
    initial, final, info = endpoints(a, n, jump)
    m = info["mover_index"]
    hop = final.positions[m] - initial.positions[m]
    atoms = initial.copy()
    middle = initial.positions[m] + hop / 2
    atoms.positions[m] = middle
    origin = middle if jump in ("w0", "w2") else initial.positions[info["si_site_index"]]
    atoms.positions -= origin
    record = dict(info, origin_shift_A=[float(-x) for x in origin], hop_length_A=float(np.linalg.norm(hop)))
    return atoms, hop / np.linalg.norm(hop), record


def displaced(saddle, mover: int, direction):
    atoms = saddle.copy()
    atoms.positions[mover] += CHECK_STEP * direction
    return atoms


def jump_method(jump: str, method: str) -> str:
    return "saddle" if jump in SYMMETRIC and method == "auto" else "neb"


def write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)   # atomic: parallel array tasks may write the summary at the same time


def relaxed_energy(directory: Path):
    return qe.read_result(directory)["energy_eV"] if qe.is_done(directory) else None


def saddle_result(root: Path, a: float, n: int, jump: str, e_i: float | None):
    """Barrier and checks of a symmetric saddle, or None when the relaxation is not finished."""
    d, d_check = root / "saddle" / jump, root / "saddle" / f"{jump}_check"
    if not qe.is_done(d):
        return None
    guess, along, info = saddle_guess(a, n, jump)
    m = info["mover_index"]
    relaxed = qe.read_positions(d, guess)
    drift = float((relaxed.positions[m] - guess.positions[m]) @ along)
    e_s = qe.read_result(d)["energy_eV"]
    sym = qe.read_symmetry(d)
    rec = {"E_saddle_eV": e_s, "barrier_eV": (e_s - e_i) if e_i is not None else None,
           "symmetry_operations": sym["symmetry_operations"], "symmetry_expected": SYMMETRIC[jump],
           "dense_fft": sym["dense_fft"],
           # the saddle cell is shifted by multiples of a/4: no grid offset against the endpoint if this holds
           "fft_grid_commensurate": (all(v % (4 * n) == 0 for v in sym["dense_fft"])
                                     if sym["dense_fft"] else None),
           "mover_drift_along_jump_A": drift, "mover_on_symmetric_position": abs(drift) < ON_SITE_TOL,
           "curvature_check": None, "verified": False}
    if qe.is_done(d_check):
        # the check must belong to this relaxed saddle
        expected = displaced(relaxed, m, along)
        offset = find_mic(qe.read_positions(d_check, expected).positions - expected.positions,
                          expected.cell, pbc=True)[1].max()
        push = float(qe.read_forces(d_check)[m] @ along)
        rec["curvature_check"] = {
            "displacement_A": CHECK_STEP, "geometry_matches_saddle": bool(offset < 1e-4),
            "force_along_jump_eV_A": push, "curvature_eV_A2": -push / CHECK_STEP,
            "E_minus_saddle_eV": qe.read_result(d_check)["energy_eV"] - e_s,
            "curvature_negative": push > 0}
        rec["verified"] = bool(offset < 1e-4 and push > 0 and rec["mover_on_symmetric_position"])
    return rec


def collect(root: Path, a: float, n: int) -> dict:
    """Finished endpoint energies, symmetric saddles and NEB barriers, read only.

    A verified symmetric saddle is used for w0, w1, w2; a converged NEB of the same jump is used when there
    is none, and is compared with it when both exist.
    """
    jumps, barriers = {}, {"w3": {}, "w4": {}}
    for jump, (_, _, shell) in JUMPS.items():
        _, _, info = endpoints(a, n, jump)
        e_i = relaxed_energy(root / "endpoints" / info["initial"])
        # the final state of w0, w1, w2 is the mirror image of the initial one
        e_f = relaxed_energy(root / "endpoints" / info["final"])
        rec = {"initial": info["initial"], "final": info["final"], "mover": info["mover"],
               "shell_after": shell, "E_initial_relax_eV": e_i, "E_final_relax_eV": e_f,
               "E_final_minus_initial_relax_eV": (e_f - e_i) if None not in (e_i, e_f) else None,
               "barrier_from": None}
        directory = root / "neb" / jump
        r = neb.read_result(directory) if neb.is_done(directory) else None
        if jump in SYMMETRIC:
            s = rec["saddle"] = saddle_result(root, a, n, jump, e_i)
            if s and s["verified"] and s["barrier_eV"] is not None:
                barriers[jump], rec["barrier_from"] = s["barrier_eV"], "symmetric saddle"
            elif r:
                barriers[jump], rec["barrier_from"] = r["barrier_forward_eV"], "neb"
            if r and s and s["barrier_eV"] is not None:
                rec["neb_minus_saddle_eV"] = r["barrier_forward_eV"] - s["barrier_eV"]
        elif r:
            barriers["w3"][shell] = r["barrier_forward_eV"]
            barriers["w4"][shell] = r["barrier_reverse_eV"]
            rec["barrier_from"] = "neb"
        rec["neb"] = r
        jumps[jump] = rec
    complete = all(w in barriers for w in ("w0", "w1", "w2")) and barriers["w3"]
    return {"jumps": jumps, "barriers_eV": barriers if complete else None,
            "shells_complete": sorted(barriers["w3"]) == sorted(diffusion.SHELL_MULTIPLICITY),
            "barriers_note": "w3/w4 keyed by shell (2, 3, 4); w4 = reverse barrier of the w3 path"}


def dense_sources(root: Path, a: float, n: int, si_sub: Path | None) -> dict:
    """Name -> Atoms of every finished geometry that the dense stage needs."""
    out = {"perfect": lattice(a, n)}
    if si_sub and (si_sub / "pw.out").exists():
        out["si_sub"] = qe.read_positions(si_sub, step2.configurations(a, n)["si_sub"][0])
    saddles = collect(root, a, n)["jumps"]
    for jump in JUMPS:
        initial, final, info = endpoints(a, n, jump)
        states = [(info["initial"], initial)] + ([] if jump in SYMMETRIC else [(info["final"], final)])
        for name, atoms in states:
            d = root / "endpoints" / name
            if name not in out and qe.is_done(d):
                out[name] = qe.read_positions(d, atoms)
        if jump in SYMMETRIC:
            if saddles[jump]["saddle"] and saddles[jump]["saddle"]["verified"]:
                out[f"{jump}_saddle"] = qe.read_positions(root / "saddle" / jump, saddle_guess(a, n, jump)[0])
        elif neb.is_done(root / "neb" / jump):
            out[f"{jump}_saddle"] = neb.highest_image(root / "neb" / jump, initial)
    return out


def collect_dense(directory: Path, n: int) -> dict:
    """E_f, E_b and the barriers from the finished dense runs, read only; None where a run is missing."""
    e = {d.name: relaxed_energy(d) for d in sorted(directory.iterdir()) if d.is_dir()} if directory.exists() else {}
    sites = 4 * n ** 3

    def diff(*terms):
        values = [(c, e.get(name)) for c, name in terms]
        return None if any(v is None for _, v in values) else sum(c * v for c, v in values)

    b = {"w3": {}, "w4": {}}
    for jump, (_, _, shell) in JUMPS.items():
        first = "si_v_1nn" if jump != "w0" else "pure_vacancy"
        forward = diff((1, f"{jump}_saddle"), (-1, first))
        if forward is None:
            continue
        if jump in SYMMETRIC:
            b[jump] = forward
        else:
            b["w3"][shell], b["w4"][shell] = forward, diff((1, f"{jump}_saddle"), (-1, f"{jump}_final"))
    shells = sorted(diffusion.SHELL_MULTIPLICITY)
    complete = (all(w in b for w in SYMMETRIC) and sorted(b["w3"]) == shells
                and all(v is not None for v in b["w4"].values()))
    return {"energies_eV": e, "barriers_eV": b, "complete": complete,
            "E_f_vacancy_eV": diff((1, "pure_vacancy"), (-(sites - 1) / sites, "perfect")),
            "E_b_Si_V_1nn_eV": diff((1, "si_v_1nn"), (1, "perfect"), (-1, "si_sub"), (-1, "pure_vacancy"))}


def step2_comparison(summary: dict, entry: dict):
    """Repeated endpoints against step 2 (same cell, cutoff and k-points): both should agree to about 1 meV."""
    energies = entry.get("energies_eV")
    if not energies:
        return None
    pairs = {"vacancy": summary["jumps"]["w0"]["E_initial_relax_eV"],
             "si_vac_1nn": summary["jumps"]["w2"]["E_initial_relax_eV"]}
    return {k: (v - energies[k]) if v is not None else None for k, v in pairs.items()}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--pseudo-dir", type=Path, required=True)
    p.add_argument("--step1", type=Path, required=True, help="step-1 summary.json")
    p.add_argument("--step2", type=Path, help="step-2 summary.json of the same functional (for D(T))")
    p.add_argument("--functional", choices=("PBE", "PBEsol"), required=True)
    p.add_argument("--size", type=int, default=3, help="n of the n x n x n conventional supercell")
    p.add_argument("--jumps", nargs="+", choices=list(JUMPS), default=list(JUMPS))
    p.add_argument("--stage", choices=("all", "endpoints", "saddle", "neb", "dense", "collect"),
                   default="all")
    p.add_argument("--method", choices=("auto", "neb"), default="auto",
                   help="auto: symmetric saddle for w0, w1, w2 and NEB for w3; neb: NEB for every jump")
    p.add_argument("--nimages", type=int, default=5, help="QE num_of_images, endpoints included")
    p.add_argument("--kpts-prim", type=int, help="k-point density as n of an n^3 mesh on the primitive cell "
                   "(default: the step-1 choice); results go to n<size>_k<this>")
    p.add_argument("--kpts-dense", type=int, default=8, help="n of the n^3 supercell mesh of the final energies")
    p.add_argument("--ef-kpts", type=int, nargs="*", default=[], help="further meshes for E_f only, e.g. 10 12")
    p.add_argument("--si-sub", type=Path, help="step-2 run directory of the relaxed Si-substituted cell")
    p.add_argument("--path-thr", type=float, default=0.05, help="eV/A")
    p.add_argument("--nstep-path", type=int, default=150)
    p.add_argument("--nu", type=float, default=diffusion.DEFAULT_NU, help="attempt frequency (Hz), assumed")
    p.add_argument("--nu-file", type=Path, help="JSON {'default': nu, 'w0': nu, 'w3_2nn': nu, ...}")
    p.add_argument("--sf-kb", type=float, default=0.0, help="vacancy formation entropy (k_B), assumed")
    p.add_argument("--tmin", type=float, default=500.0)
    p.add_argument("--tmax", type=float, default=900.0)
    p.add_argument("--barrier-tol", type=float, default=0.02, help="eV, detailed-balance tolerance")
    p.add_argument("--dry-run", action="store_true", help="write inputs only (unrelaxed endpoints)")
    args = p.parse_args()

    s1 = json.loads(args.step1.read_text())
    f, n = args.functional, args.size
    a = s1["eos"][f"{f}_Al"]["a0_A"]
    ecut, n_prim, degauss = s1["ecutwfc_Ry"], s1["chosen"]["kpts_primitive_fcc"], s1["chosen"]["degauss_Ry"]
    root = args.root / f / f"n{n}"
    if args.kpts_prim and args.kpts_prim != n_prim:
        n_prim, root = args.kpts_prim, args.root / f / f"n{n}_k{args.kpts_prim}"
    k = step2.kmesh(lattice(a, n), n_prim, a)
    relax_extra = {"ions": {}, "control": {"tstress": False, "forc_conv_thr": step2.FORC_CONV_THR,
                                           "etot_conv_thr": step2.ETOT_CONV_THR, "nstep": 100}}
    s_relax = qe.Settings(functional=f, ecutwfc=ecut, kpts=k, degauss=degauss, extra=relax_extra)
    s_scf = qe.Settings(functional=f, ecutwfc=ecut, kpts=k, degauss=degauss, extra={"control": {"tstress": False}})

    def relax(atoms, d):
        qe.write_input(atoms, d, s_relax, args.pseudo_dir, calculation="relax")
        if not args.dry_run:
            qe.run(d)

    if args.stage in ("all", "endpoints"):
        for jump in args.jumps:
            initial, final, info = endpoints(a, n, jump)
            relax(initial, root / "endpoints" / info["initial"])
            if jump_method(jump, args.method) == "neb":
                relax(final, root / "endpoints" / info["final"])

    if args.stage in ("all", "saddle"):
        for jump in args.jumps:
            if jump_method(jump, args.method) != "saddle":
                continue
            atoms, along, info = saddle_guess(a, n, jump)
            d = root / "saddle" / jump
            relax(atoms, d)
            if not args.dry_run:
                atoms = qe.read_positions(d, atoms)
            d_check = root / "saddle" / f"{jump}_check"
            qe.write_input(displaced(atoms, info["mover_index"], along), d_check, s_scf, args.pseudo_dir)
            if not args.dry_run:
                qe.run(d_check)

    if args.stage in ("all", "neb"):
        for jump in args.jumps:
            if jump_method(jump, args.method) != "neb":
                continue
            initial, final, info = endpoints(a, n, jump)
            images = []
            for name, atoms in ((info["initial"], initial), (info["final"], final)):
                d = root / "endpoints" / name
                if args.dry_run:
                    images.append(atoms)
                    continue
                if not qe.is_done(d):
                    raise SystemExit(f"endpoint {d} is not relaxed; run --stage endpoints first")
                images.append(qe.read_positions(d, atoms))
            d = root / "neb" / jump
            neb.write_input(images[0], images[1], d, s_scf, args.pseudo_dir, nimages=args.nimages,
                            path_thr=args.path_thr, nstep_path=args.nstep_path)
            if not args.dry_run:
                neb.run(d)

    dense_root = root / f"dense_k{args.kpts_dense}"
    if args.stage in ("all", "dense") and not args.dry_run:
        sources = dense_sources(root, a, n, args.si_sub)
        runs = [(dense_root, name, args.kpts_dense) for name in sources]
        runs += [(root / f"ef_k{m}", name, m) for m in args.ef_kpts for name in ("perfect", "pure_vacancy")
                 if name in sources]
        for parent, name, mesh in runs:
            s_dense = qe.Settings(functional=f, ecutwfc=ecut, kpts=(mesh,) * 3, degauss=degauss,
                                  # nowf: the wavefunctions (0.1 GB per k-point) are not needed afterwards
                                  extra={"control": {"tstress": False, "disk_io": "nowf"}})
            qe.write_input(sources[name], parent / name, s_dense, args.pseudo_dir)
            qe.run(parent / name)

    summary = {"functional": f, "supercell": f"{n}x{n}x{n} conventional", "sites": 4 * n ** 3,
               "a_Al_A": a, "ecutwfc_Ry": ecut, "kpts": list(k), "degauss_Ry": degauss,
               "nimages_incl_endpoints": args.nimages, "path_thr_eV_A": args.path_thr,
               "forc_conv_thr_Ry_bohr": step2.FORC_CONV_THR,
               "geometry": {"vacancy_offset_a_half": VACANCY,
                            "mover_offset_a_half": {j: v[1] for j, v in JUMPS.items()},
                            "w3_shell_multiplicity": diffusion.SHELL_MULTIPLICITY}}
    summary.update(collect(root, a, n))
    dense = summary["dense"] = dict(kpts=[args.kpts_dense] * 3, **collect_dense(dense_root, n))
    summary["E_f_vacancy_by_mesh_eV"] = {args.kpts_dense: dense["E_f_vacancy_eV"]}
    for d in sorted(root.glob("ef_k*")):
        summary["E_f_vacancy_by_mesh_eV"][int(d.name[4:])] = collect_dense(d, n)["E_f_vacancy_eV"]
    nu = json.loads(args.nu_file.read_text()) if args.nu_file else args.nu

    def analyse(barriers, e_f, e_b, name, mesh):
        result = diffusion.analyse(barriers, a, e_f, e_b, nu, args.sf_kb, args.tmin, args.tmax,
                                   tol_eV=args.barrier_tol)
        result["energies_from_kpts"] = list(mesh)
        write_json(root / name, result)
        return {key: result[key] for key in ("Si", "Al_self_diffusion", "detailed_balance")}

    summary["diffusion"] = "not computed: the dense energies are not complete"
    if dense["complete"] and None not in (dense["E_f_vacancy_eV"], dense["E_b_Si_V_1nn_eV"]):
        summary["diffusion"] = analyse(dense["barriers_eV"], dense["E_f_vacancy_eV"], dense["E_b_Si_V_1nn_eV"],
                                       "diffusion.json", dense["kpts"])
    summary["diffusion_relax_mesh"] = "not computed: needs all of w0, w1, w2, one w3 shell and --step2"
    entry = None
    if args.step2 and args.step2.exists():
        try:
            entry = diffusion.select_step2(json.loads(args.step2.read_text()), 4 * n ** 3, ecut)
        except KeyError as err:
            summary["diffusion_relax_mesh"] = f"not computed: {err}"
        if entry and list(entry.get("kpts", k)) != list(k):
            summary["diffusion_relax_mesh"] = f"not computed: step 2 used k-points {entry['kpts']}, step 3 {list(k)}"
            entry = None
    if entry:
        summary["endpoint_minus_step2_eV"] = step2_comparison(summary, entry)
        if summary["barriers_eV"]:
            summary["diffusion_relax_mesh"] = analyse(summary["barriers_eV"], entry["E_f_vacancy_eV"],
                                                      entry["E_b_Si_V_1nn_eV"], "diffusion_relax_mesh.json", k)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("functional", "supercell", "barriers_eV", "dense",
                                              "E_f_vacancy_by_mesh_eV", "diffusion")},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
