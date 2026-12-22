"""Fast 2D stepper: the equations and the order of operations of model/pf_kks/solver.py (adaptive scheme off).

Differences that change results at round-off level only:
- The eigenstrain is dilatational, so the elastic force on eta needs one field, the trace of the total strain:
  d(e_el)/d(eta) = 2 eta e0 (C11 + 2 C12) (3 e0 eta^2 - tr eps),  tr eps(k) = (C11 + 2 C12) e0 [k N(k) k] FFT(eta^2).
- Real FFTs; the transforms of eta and X are kept from the previous step.
Maps are saved at given temperatures. A checkpoint allows an exact restart (same bits).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
from numba import njit
from scipy.fft import irfft2, rfft2

from pf_kks import kinetics
from pf_kks.grid import _frequencies
from pf_kks.io import map_filename
from pf_kks.materials import MaterialTables

HISTORY = ("T", "time", "dtime", "eta_mean", "X_al_mean", "X_mean_total", "D", "L", "Xv")


@njit(cache=True)
def _forces(eta, xa, xt, tr, cp, e0, w, Aa, Ba, Ca, At, Bt, Ct, drive, coupling):
    n, m = eta.shape
    for i in range(n):
        for j in range(m):
            e, a, t = eta[i, j], xa[i, j], xt[i, j]
            he = 6.0 * e - 6.0 * e * e
            fa, ft, mu = Aa * a * a + Ba * a + Ca, At * t * t + Bt * t + Ct, 2 * Aa * a + Ba
            drive[i, j] = (-he * (fa - ft - (a - t) * mu) + w * (2.0 * e - 6.0 * e * e + 4.0 * e * e * e)
                           + 2.0 * e * e0 * cp * (3.0 * e0 * e * e - tr[i, j]))
            coupling[i, j] = he * (a - t)


@njit(cache=True)
def _compositions(X, eta, Aa, Ba, At, Bt, xa, xt):
    n, m = eta.shape
    s = (Ba - Bt) / (2 * At)
    for i in range(n):
        for j in range(m):
            e = eta[i, j]
            h = 3.0 * e * e - 2.0 * e * e * e
            a = (X[i, j] - h * s) / ((1 - h) + h * (Aa / At))
            if a == np.inf or np.isnan(a):
                a = 1e-6
            elif a == -np.inf:
                a = -1e-6
            xa[i, j] = a
            xt[i, j] = (Aa / At) * a + s


@njit(cache=True)
def _means(eta, X):
    n, m = eta.shape
    se = sx = sm = 0.0
    k = 0
    for i in range(n):
        for j in range(m):
            se += eta[i, j]
            sx += X[i, j]
            if eta[i, j] < 0.05:
                sm += X[i, j]
                k += 1
    return se / (n * m), sx / (n * m), sm / k if k else np.nan


def strain_trace_kernel(kx, ky, C11, C12, C44):
    """k . N(k) . k with N the inverse of K_ik = C_ijkl k_j k_l, for k in the plane; zero where K is singular."""
    a, b = C11 * kx ** 2 + C44 * ky ** 2, C11 * ky ** 2 + C44 * kx ** 2
    c = (C12 + C44) * kx * ky
    det = a * b - c * c
    num = kx ** 2 * b - 2 * kx * ky * c + ky ** 2 * a
    return np.where(det > 0, num / np.where(det > 0, det, 1), 0.0)


def run(cfg, eta, X, X_al, X_th, out_dir, base_dir, step_limit, map_every_K=10.0, checkpoint_s=900.0, stop_after=None):
    """Returns (eta, X, history, finished). stop_after: steps in this call, used to test the restart."""
    out, base = Path(out_dir), Path(base_dir)
    (out / "saved_maps").mkdir(parents=True, exist_ok=True)
    tab = MaterialTables.from_npz(cfg.resolve_path(cfg.material_tables, base), cfg.c_gamma, cfg.c_eps0)
    D0 = (tab.D0 if cfg.D0 is None else cfg.D0) * cfg.c_D
    QD = tab.QD if cfg.QD is None else cfg.QD
    Meta0, Lv2, dx = cfg.Meta0 * cfg.c_Meta, cfg.vacancy_sink_distance ** 2, cfg.dx
    times, temps = np.array(cfg.schedule_time), np.array(cfg.schedule_temperature)
    n = eta.shape[:2]
    kx, ky = _frequencies(n[0], 1.0)[:, None], _frequencies(n[1], 1.0)[None, : n[1] // 2 + 1]
    if n[1] % 2 == 0:
        ky = ky.copy()
        ky[0, -1] = 0.0
    k2, ikx, iky = kx ** 2 + ky ** 2, 1j * kx, 1j * ky
    T0 = np.interp(0, times, temps)
    C11, C12, C44_0 = tab.at(T0, "C11"), tab.at(T0, "C12"), tab.at(T0, "C44")
    trace_kernel, cp = strain_trace_kernel(kx, ky, C11, C12, C44_0), C11 + 2 * C12

    def fwd(a):
        return rfft2(a, workers=cfg.fft_threads)

    def inv(a):
        return irfft2(a, s=n, workers=cfg.fft_threads)

    ck = out / "checkpoint.npz"
    if ck.exists():
        with np.load(ck) as c:
            eta, X, X_al, X_th, ek, xk = (c[q] for q in ("eta", "X", "X_al", "X_th", "ek", "xk"))
            Xv, t, D_0, next_map = (float(c[q]) for q in ("Xv", "t", "D_0", "next_map"))
            hist = {q: c["h_" + q].tolist() for q in HISTORY}
        print(f"restart at step {len(hist['T'])}, {hist['T'][-1]:.1f} K", flush=True)
    else:
        eta, X, X_al, X_th = (np.array(a[:, :, 0], order="C") for a in (eta, X, X_al, X_th))
        ek, xk = fwd(eta), fwd(X)
        Xv, t, D_0, next_map = float(kinetics.quenched_vacancy_fraction(cfg.T_quench)), 0.0, None, float(T0)
        hist = {q: [] for q in HISTORY}
    drive, coupling = np.empty_like(eta), np.empty_like(eta)
    done, saved = 0, time.time()

    def save_state():
        tmp = out / "checkpoint_new.npz"
        np.savez(tmp, eta=eta, X=X, X_al=X_al, X_th=X_th, ek=ek, xk=xk, Xv=Xv, t=t, D_0=D_0, next_map=next_map,
                 **{"h_" + q: np.asarray(v) for q, v in hist.items()})
        os.replace(tmp, ck)

    while t < step_limit.t_end and len(hist["T"]) < cfg.n_steps:
        T = float(np.interp(t, times, temps))
        g, A, B, C, At, Bt, Ct, V, e0, C44, xeq = (float(tab.at(T, q)) for q in (
            "gamma", "A_alp", "B_alp", "C_alp", "A_thet", "B_thet", "C_thet", "Vm", "epsX", "C44", "X_Si_fcc"))
        Xve = kinetics.equilibrium_vacancy_fraction(T)
        D = kinetics.si_diffusivity(T, Xv, Xve, D0, QD, cfg.diffusion_enhancement_cap)
        M = kinetics.interface_mobility(T, Meta0, cfg.QMeta)
        Deff = kinetics.effective_vacancy_diffusivity(T, Xv, Xve)
        D_0 = float(D) if D_0 is None else D_0
        kappa2, w = kinetics.gradient_and_barrier(g, cfg.lambd, cfg.alpha)
        L = float(kinetics.allen_cahn_coefficient(g, kappa2, w, M, D, A, xeq, V))
        dt = float(step_limit(T, L, A / V, t))
        Xv = float(kinetics.vacancy_relaxation(Xv, Xve, dt, Deff, Lv2))
        eta_mean, X_mean, X_matrix = _means(eta, X)
        if not np.isfinite(eta_mean + X_mean):
            raise FloatingPointError(f"non-finite fields at step {len(hist['T'])}, {T:.1f} K")
        if T >= next_map:
            np.savez_compressed(out / "saved_maps" / map_filename(t, cfg.T_start, T), T_out=np.array([T]), time=t,
                                eta=eta[:, :, None].astype(np.float32), X=X[:, :, None].astype(np.float32))
            next_map += map_every_K

        s, q = C44 * V, dt * D_0 / dx ** 2                        # energy unit, dimensionless step
        p = kinetics.normalize(D, D_0, M, M, C44, dx, g, cfg.alpha, At, Bt, Ct, A, B, C, V, L, cfg.lambd)
        tr = inv(cp * e0 * trace_kernel * fwd(eta * eta))
        _forces(eta, X_al, X_th, tr, cp / C44, e0, w / C44, A / s, B / s, C / s, At / s, Bt / s, Ct / s, drive, coupling)
        flux = ikx * fwd(coupling * inv(ikx * ek)) + iky * fwd(coupling * inv(iky * ek))
        ek = (ek - q * p["L_s"] * fwd(drive)) / (1 + q * p["L_s"] * p["kappa2_s"] * k2)
        xk = (xk + q * p["D_s"] * flux) / (1 + q * k2 * p["D_s"])
        eta = inv(ek)
        _compositions(X, eta, A, B, At, Bt, X_al, X_th)          # from X at the start of the step, as in the original
        X = inv(xk)
        for name, value in zip(HISTORY, (T, t, dt, eta_mean, X_matrix, X_mean, float(D), L, Xv)):
            hist[name].append(value)
        t += dt
        done += 1
        if time.time() - saved > checkpoint_s or done == stop_after:
            save_state()
            saved = time.time()
        if done == stop_after:
            return eta, X, hist, False
    return eta, X, hist, True
