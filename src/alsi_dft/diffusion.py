"""Vacancy-mediated diffusion in fcc: five-frequency model for a dilute solute, self-diffusion as a check.

Jumps (Lidiard, Le Claire): w0 vacancy jump in pure Al, w1 vacancy jump between two first neighbours (1NN)
of the solute, w2 solute-vacancy exchange, w3 vacancy jump from a 1NN site of the solute to a farther site
(dissociation), w4 the reverse (association).

  D_Al  = a^2 C_v w0 f0
  D_Si  = a^2 C_v p1 w2 f2,   f2 = (2 w1 + 7 F w3) / (2 w1 + 2 w2 + 7 F w3)
  C_v   = exp(S_f / k) exp(-E_f / kT)
  p1    = exp(-E_b / kT)  (E_b < 0 = attraction; alternatively p1 = w4 / w3 from the barriers)

a is the cubic lattice parameter (jump length a/sqrt(2), 12 neighbours), F(x) is Manning's closed form with
x = w4/w0, and f0 is f2 with all frequencies equal. From a 1NN site there are 7 dissociative jumps: 2 to the
second-neighbour shell, 4 to the third and 1 to the fourth. With several shells computed, w3 and w4 are the
multiplicity-weighted means of the rates (an approximation of the single-w3, single-w4 model).

Checked against Mantina et al., Phys. Rev. B 80, 184111 (2009), Eqs. (1), (2) and (4): D2 = f2 a^2 C2 w2,
f2 = (1 + 3.5 F (w3/w1)) / (1 + w2/w1 + 3.5 F (w3/w1)) (the same as above), C2 = C_v exp(-E_b/kT) in our sign.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

K_B = 8.617333262e-5          # eV/K
EV_TO_KJ_MOL = 96.48533212    # kJ/mol per eV
SHELL_MULTIPLICITY = {2: 2, 3: 4, 4: 1}   # dissociative jumps from one 1NN site to each shell
DEFAULT_NU = 1.0e13           # Hz; an assumption, not a computed value


def manning_F(x):
    """Manning's closed form for the fcc escape function F(x), x = w4/w0. F(0) = 1, F(inf) = 2/7.

    Coefficients as printed in Mantina et al., Phys. Rev. B 80, 184111 (2009), Eq. (2), where the last
    numerator term reads 1341 without x; it must be 1341 x for F(0) = 1. Manning's original paper was not
    read here. The random-walk test in tests/test_step3.py checks the resulting f0 and f2 independently.
    """
    x = np.asarray(x, dtype=float)
    num = 10 * x**4 + 180.5 * x**3 + 927 * x**2 + 1341 * x
    den = 2 * x**4 + 40.2 * x**3 + 254 * x**2 + 597 * x + 435
    return 1.0 - num / den / 7.0


def f_solute(w0, w1, w2, w3, w4):
    """Solute correlation factor of the five-frequency model (fcc)."""
    F = manning_F(np.asarray(w4, dtype=float) / np.asarray(w0, dtype=float))
    return (2 * w1 + 7 * F * w3) / (2 * w1 + 2 * w2 + 7 * F * w3)


def f0_fcc() -> float:
    """Self-diffusion correlation factor from the same formula with all frequencies equal."""
    return float(f_solute(1.0, 1.0, 1.0, 1.0, 1.0))


def rate(barrier_eV: float, T, nu: float):
    return nu * np.exp(-barrier_eV / (K_B * np.asarray(T, dtype=float)))


def vacancy_concentration(E_f: float, T, S_f_kB: float = 0.0):
    return math.exp(S_f_kB) * np.exp(-E_f / (K_B * np.asarray(T, dtype=float)))


def arrhenius_fit(T, D) -> dict:
    """Least-squares fit of ln D = ln D0 - Q/kT over the given temperatures."""
    T, D = np.asarray(T, dtype=float), np.asarray(D, dtype=float)
    slope, intercept = np.polyfit(1.0 / T, np.log(D), 1)
    D0, Q = math.exp(intercept), -slope * K_B
    fit = D0 * np.exp(-Q / (K_B * T))
    return {"D0_m2_s": D0, "Q_eV": Q, "Q_kJ_mol": Q * EV_TO_KJ_MOL,
            "max_rel_deviation": float(np.max(np.abs(fit / D - 1.0)))}


def _nu(frequencies, name: str) -> float:
    if isinstance(frequencies, dict):
        return float(frequencies.get(name, frequencies["default"]))
    return float(frequencies)


def normalise(barriers: dict) -> dict:
    """Copy of barriers with integer shell keys for w3 and w4 (JSON turns them into strings)."""
    out = {w: float(barriers[w]) for w in ("w0", "w1", "w2")}
    for w in ("w3", "w4"):
        out[w] = {int(s): float(v) for s, v in barriers[w].items()}
    if not out["w3"] or set(out["w3"]) != set(out["w4"]) or not set(out["w3"]) <= set(SHELL_MULTIPLICITY):
        raise ValueError("w3 and w4 need the same shells, a subset of 2, 3, 4")
    return out


def frequencies(T, barriers: dict, nu=DEFAULT_NU) -> dict:
    """Jump rates (Hz) at temperatures T. barriers: {"w0", "w1", "w2": eV, "w3", "w4": {shell: eV}}.
    nu: one attempt frequency, or a dict {"default": nu, "w0": ..., "w3_2nn": ..., "w4_2nn": ...}
    (the hook for phonon-based prefactors)."""
    barriers = normalise(barriers)
    out = {w: rate(barriers[w], T, _nu(nu, w)) for w in ("w0", "w1", "w2")}
    shells = sorted(barriers["w3"])
    weights = np.array([SHELL_MULTIPLICITY[s] for s in shells], dtype=float)
    for w in ("w3", "w4"):
        per_shell = [rate(barriers[w][s], T, _nu(nu, f"{w}_{s}nn")) for s in shells]
        out[w] = sum(wt * r for wt, r in zip(weights, per_shell)) / weights.sum()
    out["shells"] = shells
    return out


def diffusivities(T, barriers: dict, a_A: float, E_f: float, E_b: float | None = None, nu=DEFAULT_NU,
                  S_f_kB: float = 0.0) -> dict:
    """D_Al and D_Si (m^2/s) at temperatures T. With E_b None, p1 comes from w4/w3 only."""
    T = np.asarray(T, dtype=float)
    w = frequencies(T, barriers, nu)
    a2 = (a_A * 1e-10) ** 2
    cv = vacancy_concentration(E_f, T, S_f_kB)
    f2 = f_solute(w["w0"], w["w1"], w["w2"], w["w3"], w["w4"])
    out = {"T_K": T, "C_v": cv, "f2": f2, "f0": f0_fcc(), "w": w,
           "D_Al": a2 * cv * w["w0"] * f0_fcc(),
           "D_Si_kinetic": a2 * cv * (w["w4"] / w["w3"]) * w["w2"] * f2}
    if E_b is not None:
        out["D_Si"] = a2 * cv * np.exp(-E_b / (K_B * T)) * w["w2"] * f2
    return out


def detailed_balance(barriers: dict, E_b: float, T, nu=DEFAULT_NU, tol_eV: float = 0.02) -> dict:
    """Compare the NEB ratio w4/w3 with exp(-E_b/kT) from the step-2 binding energy. Nothing is forced.

    Per shell: E_1NN - E_shell = Ea(w4) - Ea(w3); mismatch = that minus E_b, which is the residual
    Si-vacancy interaction at that shell (same supercell) plus the barrier error."""
    barriers = normalise(barriers)
    per_shell = {}
    for s in sorted(barriers["w3"]):
        e3, e4 = barriers["w3"][s], barriers["w4"][s]
        mismatch = (e4 - e3) - E_b
        per_shell[f"{s}nn"] = {"E_1nn_minus_E_shell_eV": e4 - e3, "mismatch_eV": mismatch,
                               "within_tolerance": abs(mismatch) <= tol_eV}
    T = np.atleast_1d(np.asarray(T, dtype=float))
    w = frequencies(T, barriers, nu)
    effective = -K_B * T * np.log(w["w4"] / w["w3"]) - E_b
    return {"E_b_step2_eV": E_b, "tolerance_eV": tol_eV, "per_shell": per_shell,
            "effective_mismatch_eV": {f"{t:g}": float(m) for t, m in zip(T, effective)},
            "note": "reported, not enforced; D_Si uses exp(-E_b/kT), D_Si_kinetic uses w4/w3"}


def analyse(barriers: dict, a_A: float, E_f: float, E_b: float, nu=DEFAULT_NU, S_f_kB: float = 0.0,
            T_min: float = 500.0, T_max: float = 900.0, T_step: float = 10.0, tol_eV: float = 0.02) -> dict:
    """D(T) tables, Arrhenius D0 and Q for Si and Al, detailed-balance check, with the assumptions."""
    barriers = normalise(barriers)
    T = np.arange(T_min, T_max + 0.5 * T_step, T_step)
    d = diffusivities(T, barriers, a_A, E_f, E_b, nu, S_f_kB)
    nu_record = ({"value_Hz": float(nu), "same_for_all_jumps": True} if not isinstance(nu, dict)
                 else {"values_Hz": {k: float(v) for k, v in nu.items()}, "same_for_all_jumps": False})
    nu_record["status"] = ("ASSUMPTION: attempt frequency not computed; replace by phonon (Vineyard) "
                           "prefactors through the per-jump dict")
    table_T = [t for t in T if abs((t - T_min) % 50.0) < 1e-9 or t == T[-1]]
    pick = [int(np.argmin(abs(T - t))) for t in table_T]
    al = arrhenius_fit(T, d["D_Al"])
    al["check_Q_minus_Ef_plus_Ew0_eV"] = al["Q_eV"] - (E_f + barriers["w0"])
    return {
        "model": "five-frequency (Le Claire) with Manning F(w4/w0), fcc",
        "assumptions": {
            "attempt_frequency": nu_record,
            "vacancy_formation_entropy_kB": {"value": S_f_kB,
                                             "status": "ASSUMPTION: not computed (0 = neglected)"},
            "w3_w4_shells": {f"{s}nn": SHELL_MULTIPLICITY[s] for s in d["w"]["shells"]},
            "w3_w4_averaging": "multiplicity-weighted mean of the rates over the computed shells",
            "binding": "p1 = exp(-E_b/kT) with E_b from step 2; no binding entropy",
        },
        "inputs": {"barriers_eV": barriers, "a_A": a_A, "E_f_vacancy_eV": E_f, "E_b_Si_V_1nn_eV": E_b},
        "T_window_K": [T_min, T_max],
        "f0_from_formula": f0_fcc(),
        "Al_self_diffusion": al,
        "Si": arrhenius_fit(T, d["D_Si"]),
        "Si_kinetic_binding": arrhenius_fit(T, d["D_Si_kinetic"]),
        "detailed_balance": detailed_balance(barriers, E_b, [T_min, T_max], nu, tol_eV),
        "table": [{"T_K": float(T[i]), "C_v": float(d["C_v"][i]), "f2": float(d["f2"][i]),
                   "w4_over_w0": float(d["w"]["w4"][i] / d["w"]["w0"][i]),
                   "D_Al_m2_s": float(d["D_Al"][i]), "D_Si_m2_s": float(d["D_Si"][i]),
                   "D_Si_kinetic_m2_s": float(d["D_Si_kinetic"][i])} for i in pick],
    }


def main() -> int:
    p = argparse.ArgumentParser(description="D(T) for Si in Al from a step-3 summary and a step-2 summary")
    p.add_argument("--neb", type=Path, required=True, help="step-3 summary.json")
    p.add_argument("--step2", type=Path, help="step-2 summary.json (same functional); without it the dense "
                   "energies of the step-3 summary are used for E_f, E_b and all barriers")
    p.add_argument("--nu", type=float, default=DEFAULT_NU)
    p.add_argument("--nu-file", type=Path, help="JSON {'default': nu, 'w0': nu, ...} (overrides --nu)")
    p.add_argument("--sf-kb", type=float, default=0.0)
    p.add_argument("--tmin", type=float, default=500.0)
    p.add_argument("--tmax", type=float, default=900.0)
    p.add_argument("--tol", type=float, default=0.02)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    neb = json.loads(args.neb.read_text())
    if args.step2:
        entry = select_step2(json.loads(args.step2.read_text()), neb["sites"], neb["ecutwfc_Ry"])
        barriers = neb["barriers_eV"]
    else:
        entry = neb["dense"]
        if not entry["complete"]:
            raise SystemExit("the dense energies in the step-3 summary are not complete")
        barriers = entry["barriers_eV"]
    nu = json.loads(args.nu_file.read_text()) if args.nu_file else args.nu
    result = analyse(barriers, neb["a_Al_A"], entry["E_f_vacancy_eV"], entry["E_b_Si_V_1nn_eV"],
                     nu, args.sf_kb, args.tmin, args.tmax, tol_eV=args.tol)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("Al_self_diffusion", "Si")}, indent=2))
    return 0


def select_step2(step2: dict, sites: int, ecut: float) -> dict:
    """The step-2 result for the same supercell and cutoff."""
    for entry in step2["results"]:
        if entry["sites"] == sites and abs(entry["ecutwfc_Ry"] - ecut) < 1e-9:
            return entry
    raise KeyError(f"no step-2 result for {sites} sites at {ecut} Ry")


if __name__ == "__main__":
    raise SystemExit(main())
