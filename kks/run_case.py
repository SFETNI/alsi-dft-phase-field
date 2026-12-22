"""Run one KKS case with the DFT diffusion data; the model in model/pf_kks is used unchanged.

Material factors are those of Table 2 of the article (preprint 2407.11580): f_M 1, f_D 1, f_gamma 2.15, f_eps 0.01, f_L 0.01.
The archived reproducible_run.toml has 0.6, 1, 1.0, 0.25 instead; with these the Si core of the precipitates is lost.

Differences from the archived runs, all set here:
- smooth start: equilibrium interface profile at the precipitate contours (--sharp gives the original start);
- physical time step: --dt (s), reduced when the interface kinetics need it (--safety); the adaptive scheme is off;
- D0, Q and the vacancy formation energy are replaced together (the energy is a constant in pf_kks.kinetics).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "model")]
from pf_kks import constants, kinetics, solver  # noqa: E402
import fast  # noqa: E402
from pf_kks.config import load_config  # noqa: E402
from pf_kks.microstructure import load_precipitates, place_precipitates  # noqa: E402

EV = 96485.33212                                  # J/mol per eV
LITERATURE = 1.6 * math.exp(1.2)                  # nu 16 THz against 10 THz, S_f = 1.2 k_B (LITERATURE.md)
CONFIG = HERE / "model" / "configs" / "reproducible_run.toml"


def diffusion_data(name: str) -> dict:
    """D0 (m^2/s), QD and vacancy formation energy (J/mol); name: KKS, PBE, PBEsol, PBE-lit, PBEsol-lit."""
    if name == "KKS":
        return {"D0": None, "QD": None, "HF": constants.HF1VA}
    functional, _, prefactor = name.partition("-")
    s = json.loads((HERE.parent / "results" / "2026-12-16" / "step3" / functional / "summary.json").read_text())
    si = s["diffusion"]["Si"]
    return {"D0": si["D0_m2_s"] * (LITERATURE if prefactor == "lit" else 1.0), "QD": si["Q_eV"] * EV,
            "HF": s["dense"]["E_f_vacancy_eV"] * EV}


def smooth_start(cfg, p):
    """Equilibrium profile eta = 1 / (1 + exp(-alpha d / lambda)) at the contours of the sharp start.

    d is the signed distance in the periodic cell, so precipitates cut by the cell edge get an interface there too.
    """
    ox, oy, oz, r = p
    solid = place_precipitates(cfg.nx, cfg.ny, 1, cfg.dx, cfg.dy, cfg.dz, cfg.x_matrix, cfg.x_precipitate,
                               r, ox, oy, oz)[0][:, :, 0] > 0.5
    pad = min(60, cfg.nx)
    wide = np.pad(solid, pad, mode="wrap")
    d = distance_transform_edt(wide) - distance_transform_edt(~wide)
    d = (d - 0.5 * np.sign(d))[pad:-pad, pad:-pad] * cfg.dx
    eta = 1.0 / (1.0 + np.exp(np.clip(-cfg.alpha * d / cfg.lambd, -60, 60)))[:, :, None]
    h = 3 * eta ** 2 - 2 * eta ** 3
    return (eta, h * cfg.x_precipitate + (1 - h) * cfg.x_matrix, np.full_like(eta, cfg.x_matrix),
            np.full_like(eta, cfg.x_precipitate))


def shuffled(p, seed, box, gap=2e-9):
    """Same positions and same set of radii, radii dealt out at random; pairs keep at least the given gap."""
    ox, oy, oz, r = p
    dx, dy = (np.abs(q[:, None] - q) for q in (ox, oy))
    d = np.hypot(np.minimum(dx, box - dx), np.minimum(dy, box - dy))
    np.fill_diagonal(d, np.inf)
    rng, r = np.random.default_rng(seed), np.array(r)
    for _ in range(200 * len(r)):                     # random swaps, each kept only if all gaps stay open
        i, j = rng.integers(len(r), size=2)
        r[[i, j]] = r[[j, i]]
        if min((d[i] - r[i] - r).min(), (d[j] - r[j] - r).min()) < gap:
            r[[i, j]] = r[[j, i]]
    return ox, oy, oz, r


class StepLimit:
    """dt = min(dt_max, safety / (L A / V_m)): the explicit Allen-Cahn step is limited by the chemical stiffness."""

    def __init__(self, dt_max, safety, t_end):
        self.dt_max, self.safety, self.t_end = dt_max, safety, t_end

    def __call__(self, T, L, stiffness, t):
        return min(self.dt_max, self.safety / (L * stiffness))


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--diffusion", default="KKS", choices=("KKS", "PBE", "PBEsol", "PBE-lit", "PBEsol-lit"))
    a.add_argument("--n", type=int, default=735)
    a.add_argument("--dt", type=float, default=0.074)
    a.add_argument("--safety", type=float, default=0.2)
    a.add_argument("--max-steps", type=int, default=200000)
    a.add_argument("--t-end", type=float, default=975.0, help="s; 975 s is 725 K at 20 K/min")
    a.add_argument("--t-start-K", type=float, default=400.0, help="start of the ramp; other than 400 K only for tests")
    a.add_argument("--mobility", type=float, default=1.0, help="factor on the interface mobility")
    a.add_argument("--gamma", type=float, default=2.15, help="interface-energy factor")
    a.add_argument("--misfit", type=float, default=0.01, help="misfit-strain factor c_eps0")
    a.add_argument("--no-excess-vacancies", action="store_true")
    a.add_argument("--arrangement", type=int, default=0, help="0 as archived; other numbers deal the radii out anew")
    a.add_argument("--sharp", action="store_true")
    a.add_argument("--threads", type=int, default=1)
    a.add_argument("--maps", type=int, default=40, help="reference solver only; the fast one saves a map every 10 K")
    a.add_argument("--reference-solver", action="store_true", help="the original solver (about 10 times slower)")
    a.add_argument("--stop-after", type=int, help="stop after this many steps and keep a checkpoint (tests)")
    o = a.parse_args()

    data = diffusion_data(o.diffusion)
    kinetics.HF1VA = data["HF"]
    cfg = load_config(CONFIG, nx=o.n, ny=o.n, D0=data["D0"], QD=data["QD"], c_gamma=o.gamma, c_eps0=o.misfit, c_Meta=o.mobility,
                      fft_threads=o.threads, n_map_saves=o.maps, n_surface_samples=500, x_equilibrium=-1.0,
                      schedule_temperature=[o.t_start_K, o.t_start_K + 450], n_steps=o.max_steps,
                      T_quench=o.t_start_K if o.no_excess_vacancies else 850)
    cfg.dtime_min_divisor, cfg.dtime_max = 1e12, 1e30

    o.out.mkdir(parents=True, exist_ok=True)
    ignored = ("out", "stop_after", "threads")
    arguments = {k: str(v) for k, v in vars(o).items() if k not in ignored}
    case = o.out / "case.json"
    if (o.out / "checkpoint.npz").exists() and {"arrangement": "0", **json.loads(case.read_text())["arguments"]} != arguments:
        raise SystemExit(f"{o.out} holds a checkpoint of a different case")
    case.write_text(json.dumps({"arguments": arguments, "diffusion": data, "config": cfg.to_dict()}, indent=2))
    p = load_precipitates(cfg.resolve_path(cfg.precipitates, CONFIG.parent))
    if o.arrangement:
        p = shuffled(p, o.arrangement, cfg.nx * cfg.dx)
    if o.sharp:
        ox, oy, oz, r = p
        state = place_precipitates(cfg.nx, cfg.ny, 1, cfg.dx, cfg.dy, cfg.dz, cfg.x_matrix, cfg.x_precipitate,
                                   r, ox, oy, oz)
    else:
        state = smooth_start(cfg, p)
    t0 = time.time()
    limit = StepLimit(o.dt, o.safety, o.t_end)
    if o.reference_solver:
        res = solver.run(cfg, *state, out_dir=str(o.out), base_dir=str(CONFIG.parent), verbose=False, step_limit=limit)
        eta, X, h, finished = res.eta[:, :, 0], res.X[:, :, 0], res.history, True
    else:
        eta, X, h, finished = fast.run(cfg, *state, out_dir=o.out, base_dir=CONFIG.parent, step_limit=limit,
                                       stop_after=o.stop_after)
    if not finished:
        print(f"{o.out.name}: stopped at step {len(h['T'])}, {time.time() - t0:.0f} s")
        return 0
    h = {k: np.asarray(v) for k, v in h.items()}
    np.savez_compressed(o.out / "history.npz", **h, eta=eta[:, :, None], X=X[:, :, None])
    finite = bool(np.isfinite(eta).all() and np.isfinite(X).all())
    print(f"{o.out.name}: {len(h['T'])} steps, {h['T'][-1]:.1f} K, last dt {h['dtime'][-1]:.4f} s, "
          f"{time.time() - t0:.0f} s, finite {finite}, eta {eta.min():.3f} to {eta.max():.3f}, "
          f"total Si {state[1].mean():.5f} to {X.mean():.5f}, matrix X {h['X_al_mean'][-1]:.5f}, "
          f"fraction {h['eta_mean'][-1]:.5f}", flush=True)
    return 0 if finite else 1


if __name__ == "__main__":
    raise SystemExit(main())
