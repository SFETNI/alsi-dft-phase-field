"""Small neb.x driver: write a climbing-image NEB input, run it, read the barrier.

Same pattern as qe.py: the engine part of neb.in is the pw.x input written by qe.input_text, the run is
stamped with the sha256 of neb.in, and the output is parsed with our own regular expressions.

An interrupted run continues: neb.x writes neb.path before and after every iteration, and run() starts it
again with neb_restart.in (neb.in with restart_mode = 'restart') when that path belongs to the same neb.in.
Formats, file names and restart rules follow the QE 7.3.1 sources (NEB/src: path_formats, path_io_routines,
path_base, neb_input).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
from ase import Atoms

from . import qe


def _positions_block(atoms: Atoms) -> str:
    lines = [f"{s} {x:.10f} {y:.10f} {z:.10f}" for s, (x, y, z)
             in zip(atoms.get_chemical_symbols(), atoms.positions)]
    return "ATOMIC_POSITIONS angstrom\n" + "\n".join(lines) + "\n"


def path_namelist(nimages: int, path_thr: float, nstep_path: int, opt_scheme: str = "broyden") -> str:
    """&PATH namelist. nimages counts all images, both endpoints included (QE num_of_images)."""
    if nimages < 4:
        raise ValueError("neb.x needs num_of_images >= 4")
    return ("&PATH\n"
            "   restart_mode = 'from_scratch'\n"
            "   string_method = 'neb'\n"
            f"   opt_scheme = '{opt_scheme}'\n"
            "   CI_scheme = 'auto'\n"
            f"   num_of_images = {nimages}\n"
            f"   nstep_path = {nstep_path}\n"
            f"   path_thr = {path_thr}\n"
            "   ds = 1.0\n"
            "   k_max = 0.3\n"
            "   k_min = 0.2\n"
            "   first_last_opt = .false.\n"
            "/\n")


def input_text(first: Atoms, last: Atoms, settings: qe.Settings, pseudo_dir: Path, nimages: int = 5,
               path_thr: float = 0.05, nstep_path: int = 150, prefix: str = "neb") -> tuple[str, dict]:
    """Full neb.in text: &PATH plus the pw.x engine input with FIRST_IMAGE and LAST_IMAGE."""
    if first.get_chemical_symbols() != last.get_chemical_symbols():
        raise ValueError("endpoints must have the same atoms in the same order")
    if abs(first.cell.array - last.cell.array).max() > 1e-8:
        raise ValueError("endpoints must share the cell")
    # neb.x 7.3.1 writes its xml file before it computes the forces (compute_scf.f90: punch, then forces). With
    # tprnfor it writes the force array of the first image uninitialised and crashes. It always computes forces.
    control = dict(settings.extra.get("control", {}), tprnfor=False, tstress=False)
    settings = replace(settings, extra=dict(settings.extra, control=control))
    engine, record = qe.input_text(first, settings, pseudo_dir, calculation="scf", prefix=prefix)
    start = engine.index("ATOMIC_POSITIONS")
    lines = engine[start:].splitlines(keepends=True)
    block_end = start + sum(len(line) for line in lines[:len(first) + 1])
    positions = ("BEGIN_POSITIONS\nFIRST_IMAGE\n" + _positions_block(first)
                 + "LAST_IMAGE\n" + _positions_block(last) + "END_POSITIONS\n")
    engine = engine[:start] + positions + engine[block_end:]
    text = ("BEGIN\nBEGIN_PATH_INPUT\n" + path_namelist(nimages, path_thr, nstep_path)
            + "END_PATH_INPUT\nBEGIN_ENGINE_INPUT\n" + engine.rstrip("\n") + "\n"
            + "END_ENGINE_INPUT\nEND\n")
    record.update(calculation="neb", nimages=nimages, path_thr_eV_A=path_thr, nstep_path=nstep_path,
                  ci_scheme="auto", opt_scheme="broyden")
    return text, record


def write_input(first: Atoms, last: Atoms, directory: Path, settings: qe.Settings, pseudo_dir: Path,
                **path_options) -> Path:
    """Write directory/neb.in and directory/settings.json; return the input path."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    text, record = input_text(first, last, settings, pseudo_dir, **path_options)
    path = directory / "neb.in"
    qe.write_if_changed(path, text)
    qe.write_if_changed(directory / "settings.json", json.dumps(record, indent=2) + "\n")
    return path


def _input_digest(directory: Path) -> str:
    return hashlib.sha256((Path(directory) / "neb.in").read_bytes()).hexdigest()


def _path_complete(path: Path, nimages: int, nat: int) -> bool:
    """True when the restart file holds every image (a kill during the write leaves a shorter file)."""
    if not path.exists():
        return False
    text = path.read_text(errors="replace")
    return (text.startswith("RESTART INFORMATION") and text.count("Image:") == nimages
            and text.endswith("\n") and len(text.splitlines()) >= 9 + nimages * (nat + 2))


def _prepare_start(directory: Path) -> str:
    """Name of the input to run: neb_restart.in when a complete path of this neb.in exists, else neb.in.

    A path left by another input is renamed, never reused and never deleted.
    """
    path, owner = directory / "neb.path", directory / "neb.path.sha256"
    text = (directory / "neb.in").read_text()
    nimages = re.search(r"num_of_images\s*=\s*(\d+)", text)
    nat = re.search(r"\bnat\s*=\s*(\d+)", text)
    if nimages and nat and owner.exists() and owner.read_text().strip() == _input_digest(directory):
        size = int(nimages.group(1)), int(nat.group(1))
        if not _path_complete(path, *size):
            # neb.x also keeps the path of every iteration as tmp/neb.path<iteration>
            copies = [p for p in (directory / "tmp").glob("neb.path*") if _path_complete(p, *size)]
            if copies:
                shutil.copyfile(max(copies, key=lambda p: p.stat().st_mtime), path)
        if _path_complete(path, *size):
            (directory / "neb_restart.in").write_text(
                text.replace("restart_mode = 'from_scratch'", "restart_mode = 'restart'"))
            return "neb_restart.in"
    for old in [path] + sorted((directory / "tmp").glob("neb.path*")):
        if old.exists():
            os.replace(old, _free_name(old.with_name("old_" + old.name)))
    owner.write_text(_input_digest(directory) + "\n")
    return "neb.in"


def _free_name(path: Path) -> Path:
    """path with the first unused number appended."""
    i = 1
    while path.with_name(f"{path.name}.{i}").exists():
        i += 1
    return path.with_name(f"{path.name}.{i}")


HARTREE_TO_EV = 2 * qe.RY_TO_EV


def read_path(directory: Path, reference: Atoms) -> tuple[list[float], list[Atoms]]:
    """Energies (eV) and geometries of all images in neb.path (written in hartree and bohr)."""
    path, nat = Path(directory) / "neb.path", len(reference)
    blocks = path.read_text(errors="replace").split("Image:")[1:]
    if not blocks or not _path_complete(path, len(blocks), nat):
        raise ValueError(f"no complete path in {path}")
    energies, images = [], []
    for block in blocks:
        lines = block.splitlines()
        energies.append(float(lines[1]) * HARTREE_TO_EV)
        atoms = reference.copy()
        atoms.positions = np.array([[float(v) for v in line.split()[:3]] for line in lines[2:2 + nat]]) * qe.BOHR_A
        images.append(atoms)
    return energies, images


def highest_image(directory: Path, reference: Atoms) -> Atoms:
    """Geometry of the saddle image of a finished NEB; neb.path and neb.out must tell the same story."""
    energies, images = read_path(directory, reference)
    printed = read_result(directory)["image_energies_eV"]
    if len(printed) != len(energies) or max(abs(a - b) for a, b in zip(printed, energies)) > 1e-3:
        raise ValueError(f"neb.path and neb.out of {directory} do not belong together")
    return images[max(range(len(energies)), key=energies.__getitem__)]


_CONVERGED = re.compile(r"convergence achieved in\s+(\d+)\s+iterations")
_ACT_FWD = re.compile(r"activation energy \(->\)\s*=\s*(-?\d+\.\d+)\s*eV")
_ACT_BWD = re.compile(r"activation energy \(<-\)\s*=\s*(-?\d+\.\d+)\s*eV")
_CLIMB = re.compile(r"climbing image\s*=\s*(\d+)")
_TABLE_HEAD = re.compile(r"image\s+energy \(eV\)\s+error \(eV/A\)\s+frozen")
_ROW = re.compile(r"^\s*(\d+)\s+(-?\d+\.\d+)\s+(\d+\.\d+)\s+([TF])\s*$")


def _last_table(text: str) -> list[tuple[int, float, float]]:
    heads = list(_TABLE_HEAD.finditer(text))
    if not heads:
        return []
    rows = []
    for line in text[heads[-1].end():].splitlines()[1:]:
        m = _ROW.match(line)
        if m:
            rows.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
        elif rows or line.strip():
            break
    return rows


def is_done(directory: Path) -> bool:
    """True only for a converged NEB of the current neb.in: 'convergence achieved', a final energy
    table, and the input digest stamped after the run matches neb.in. Unconverged runs are not done."""
    directory = Path(directory)
    out, stamp = directory / "neb.out", directory / "neb.in.sha256"
    if not (out.exists() and stamp.exists() and (directory / "neb.in").exists()):
        return False
    text = out.read_text(errors="replace")
    return (_CONVERGED.search(text) is not None
            and "reached the maximum number of steps" not in text
            and len(_last_table(text)) >= 3
            and stamp.read_text().strip() == _input_digest(directory))


def run(directory: Path, command: str | None = None) -> Path:
    """Run neb.x in directory unless a converged neb.out exists; continue an interrupted run.

    Command from $NEB_COMMAND by default. Earlier outputs are kept as neb.out.1, neb.out.2, ...
    """
    directory = Path(directory)
    out = directory / "neb.out"
    if is_done(directory):
        return out
    command = command or os.environ.get("NEB_COMMAND", "neb.x")
    stamp = directory / "neb.in.sha256"
    stamp.unlink(missing_ok=True)
    (directory / "tmp").mkdir(exist_ok=True)    # neb.x does not create outdir itself when it restarts
    start = _prepare_start(directory)
    if out.exists():
        os.replace(out, _free_name(out))
    with open(out, "wb") as stdout:
        proc = subprocess.run(shlex.split(command) + ["-inp", start], cwd=directory,
                              stdin=subprocess.DEVNULL, stdout=stdout,
                              stderr=subprocess.STDOUT, check=False)
    if proc.returncode == 0:
        stamp.write_text(_input_digest(directory) + "\n")
    if proc.returncode != 0 or not is_done(directory):
        stamp.unlink(missing_ok=True)
        raise RuntimeError(f"neb.x failed or did not converge in {directory} (exit {proc.returncode}); "
                           "see neb.out")
    return out


def read_result(directory: Path) -> dict:
    """Barriers from the last image table of neb.out (energies in eV).

    forward = max(E) - E(first image), reverse = max(E) - E(last image). The activation energies printed
    by neb.x are kept for comparison.
    """
    text = (Path(directory) / "neb.out").read_text(errors="replace")
    rows = _last_table(text)
    if len(rows) < 3:
        raise ValueError(f"no image energy table in {directory}/neb.out")
    energies = [e for _, e, _ in rows]
    top = max(range(len(energies)), key=energies.__getitem__)
    fwd, bwd, climb, conv = (_ACT_FWD.findall(text), _ACT_BWD.findall(text), _CLIMB.findall(text),
                             _CONVERGED.findall(text))
    return {"image_energies_eV": energies,
            "image_errors_eV_A": [err for _, _, err in rows],
            "barrier_forward_eV": energies[top] - energies[0],
            "barrier_reverse_eV": energies[top] - energies[-1],
            "highest_image": rows[top][0],
            "climbing_image": int(climb[-1]) if climb else None,
            "printed_activation_forward_eV": float(fwd[-1]) if fwd else None,
            "printed_activation_reverse_eV": float(bwd[-1]) if bwd else None,
            "iterations": int(conv[-1]) if conv else None,
            "converged": bool(conv)}
