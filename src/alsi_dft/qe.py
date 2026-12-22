"""Small, explicit Quantum ESPRESSO driver: write pw.x input, run it, read the result.

Inputs are written with ase.io (espresso-in) and outputs read with ase.io (espresso-out), so every
calculation leaves a plain pw.x input and output on disk that can be rerun without this package.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shlex
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import ase.io
import numpy as np
from ase import Atoms

SSSP_VERSION = "1.3.0"
RY_TO_EV = 13.605693122994


@dataclass(frozen=True)
class Settings:
    functional: str = "PBE"          # "PBE" or "PBEsol"; selects the SSSP library
    ecutwfc: float | None = None     # Ry; None = largest SSSP recommendation of the elements present
    dual: float | None = None        # ecutrho / ecutwfc; None = largest SSSP recommendation
    kpts: tuple[int, int, int] = (16, 16, 16)
    koffset: tuple[int, int, int] = (0, 0, 0)
    occupations: str = "smearing"    # "fixed" for semiconductors (bulk Si): smearing in a gap oscillates
    smearing: str = "mv"
    degauss: float = 0.02            # Ry
    spin: bool = False
    conv_thr: float = 1e-10          # Ry, total for the cell
    extra: dict = field(default_factory=dict)  # merged into input_data sections, e.g. {"ions": {...}}

    def as_dict(self) -> dict:
        return asdict(self)


def sssp_table(pseudo_dir: Path, functional: str) -> dict:
    """Return the SSSP efficiency table {element: {"filename", "cutoff_wfc", "cutoff_rho"}}."""
    path = Path(pseudo_dir) / f"SSSP_{SSSP_VERSION}_{functional}_efficiency.json"
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def pseudo_subdir(pseudo_dir: Path, functional: str) -> Path:
    return Path(pseudo_dir) / f"SSSP_{SSSP_VERSION}_{functional}_efficiency"


def resolve_cutoffs(atoms: Atoms, table: dict, settings: Settings) -> tuple[float, float]:
    elements = sorted(set(atoms.get_chemical_symbols()))
    wfc = max(float(table[e]["cutoff_wfc"]) for e in elements)
    rho = max(float(table[e]["cutoff_rho"]) for e in elements)
    ecutwfc = float(settings.ecutwfc) if settings.ecutwfc is not None else wfc
    dual = float(settings.dual) if settings.dual is not None else max(rho / wfc, 4.0)
    return ecutwfc, dual * ecutwfc


def input_text(atoms: Atoms, settings: Settings, pseudo_dir: Path, calculation: str = "scf",
               prefix: str = "pw") -> tuple[str, dict]:
    """Return the pw.x input text and its settings record (nothing written to disk)."""
    table = sssp_table(pseudo_dir, settings.functional)
    elements = sorted(set(atoms.get_chemical_symbols()))
    pseudopotentials = {e: table[e]["filename"] for e in elements}
    ecutwfc, ecutrho = resolve_cutoffs(atoms, table, settings)

    system = {"ecutwfc": ecutwfc, "ecutrho": ecutrho, "occupations": settings.occupations}
    if settings.occupations == "smearing":
        system.update(smearing=settings.smearing, degauss=settings.degauss)
    if settings.spin:
        system["nspin"] = 2
        system["starting_magnetization"] = {e: (0.5 if e == "Fe" else 0.0) for e in elements}
    input_data = {
        "control": {"calculation": calculation, "prefix": prefix, "outdir": "./tmp",
                    "pseudo_dir": str(pseudo_subdir(pseudo_dir, settings.functional).resolve()),
                    "tprnfor": True, "tstress": True, "disk_io": "low"},
        "system": system,
        "electrons": {"conv_thr": settings.conv_thr, "mixing_beta": 0.4},
    }
    if calculation in ("relax", "vc-relax"):
        input_data["ions"] = {"ion_dynamics": "bfgs"}
    if calculation == "vc-relax":
        input_data["cell"] = {"cell_dynamics": "bfgs"}
    for section, values in settings.extra.items():
        input_data.setdefault(section, {}).update(values)

    buffer = io.StringIO()
    ase.io.write(buffer, atoms, format="espresso-in", input_data=input_data,
                 pseudopotentials=pseudopotentials, kpts=settings.kpts, koffset=settings.koffset)
    text = buffer.getvalue()
    # ASE 3.23 writes empty &FCP and &RISM namelists, which pw.x older than 7.1 rejects.
    for name in ("FCP", "RISM"):
        text = text.replace(f"&{name}\n/\n", "")
    record = {"settings": settings.as_dict(), "ecutwfc": ecutwfc, "ecutrho": ecutrho,
              "pseudopotentials": pseudopotentials, "sssp": f"SSSP {SSSP_VERSION} {settings.functional} efficiency",
              "calculation": calculation}
    return text, record


def write_if_changed(path: Path, text: str) -> None:
    """Write text unless the file already holds it (concurrent jobs then only read shared inputs)."""
    path = Path(path)
    if path.exists() and path.read_text() == text:
        return
    path.write_text(text)


def write_input(atoms: Atoms, directory: Path, settings: Settings, pseudo_dir: Path,
                calculation: str = "scf", prefix: str = "pw") -> Path:
    """Write directory/pw.in and directory/settings.json; return the input path."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    text, record = input_text(atoms, settings, pseudo_dir, calculation, prefix)
    path = directory / "pw.in"
    write_if_changed(path, text)
    write_if_changed(directory / "settings.json", json.dumps(record, indent=2) + "\n")
    return path


def _input_digest(directory: Path) -> str:
    return hashlib.sha256((Path(directory) / "pw.in").read_bytes()).hexdigest()


def is_done(directory: Path) -> bool:
    """True only for a converged run of the current pw.in: final energy present, no
    non-convergence stop, and the input digest stamped after the run matches pw.in."""
    directory = Path(directory)
    out, stamp = directory / "pw.out", directory / "pw.in.sha256"
    if not (out.exists() and stamp.exists()):
        return False
    text = out.read_text(errors="replace")
    relax = re.search(r"calculation\s*=\s*'(vc-)?relax'", (directory / "pw.in").read_text()) is not None
    return ("JOB DONE." in text and "convergence NOT achieved" not in text
            and _ENERGY.search(text) is not None
            and (not relax or "bfgs converged" in text)
            and stamp.read_text().strip() == _input_digest(directory))


def run(directory: Path, command: str | None = None) -> Path:
    """Run pw.x in directory unless a finished pw.out exists. Command from $PW_COMMAND by default."""
    directory = Path(directory)
    out = directory / "pw.out"
    if is_done(directory):
        return out
    command = command or os.environ.get("PW_COMMAND", "pw.x")
    stamp = directory / "pw.in.sha256"
    stamp.unlink(missing_ok=True)
    with open(out, "wb") as stdout:  # -in instead of stdin: reliable under srun/mpirun
        proc = subprocess.run(shlex.split(command) + ["-in", "pw.in"], cwd=directory,
                              stdin=subprocess.DEVNULL, stdout=stdout,
                              stderr=subprocess.STDOUT, check=False)
    if proc.returncode == 0:
        stamp.write_text(_input_digest(directory) + "\n")
    if proc.returncode != 0 or not is_done(directory):
        stamp.unlink(missing_ok=True)
        raise RuntimeError(f"pw.x failed or did not converge in {directory} (exit {proc.returncode}); "
                           "see pw.out")
    return out


BOHR_A = 0.529177210903
_ENERGY = re.compile(r"^!\s+total energy\s+=\s+(-?\d+\.\d+)\s+Ry", re.M)
_NAT = re.compile(r"number of atoms/cell\s+=\s+(\d+)")
_VOLUME = re.compile(r"unit-cell volume\s+=\s+(\d+\.\d+)\s+\(a\.u\.\)\^3")
_FORCE = re.compile(r"Total force\s+=\s+(\d+\.\d+)")
_PRESSURE = re.compile(r"P=\s*(-?\d+\.\d+)")


def read_result(directory: Path) -> dict:
    """Final total energy (eV) and summary quantities of a finished pw.x run.

    Parsed from pw.out directly; ase's espresso-out reader needs the k-point list, which pw.x
    suppresses for more than 100 k-points unless verbosity is high.
    """
    text = (Path(directory) / "pw.out").read_text(errors="replace")
    energies = _ENERGY.findall(text)
    if not energies:
        raise ValueError(f"no final total energy in {directory}/pw.out")
    volumes = _VOLUME.findall(text)
    forces = _FORCE.findall(text)
    pressures = _PRESSURE.findall(text)
    return {"energy_eV": float(energies[-1]) * RY_TO_EV,
            "natoms": int(_NAT.search(text).group(1)),
            "volume_A3": float(volumes[-1]) * BOHR_A ** 3 if volumes else None,
            "total_force_Ry_bohr": float(forces[-1]) if forces else None,
            "pressure_kbar": float(pressures[-1]) if pressures else None,
            "scf_cycles": len(energies)}


_FORCE_ROW = re.compile(r"^\s*atom\s+(\d+)\s+type\s+\d+\s+force =\s*(-?\d+\.\d+)\s*(-?\d+\.\d+)\s*(-?\d+\.\d+)", re.M)
_SYMMETRY = re.compile(r"^\s*(\d+) Sym\. Ops\.", re.M)
_DENSE_FFT = re.compile(r"Dense\s+grid:.*FFT dimensions:\s*\(\s*(\d+),\s*(\d+),\s*(\d+)\)")


def read_forces(directory: Path) -> np.ndarray:
    """Last total forces of pw.out in eV/A, one row per atom."""
    text = (Path(directory) / "pw.out").read_text(errors="replace")
    blocks = text.split("Forces acting on atoms")
    nat = int(_NAT.search(text).group(1))
    rows = _FORCE_ROW.findall(blocks[-1])[:nat] if len(blocks) > 1 else []
    if [int(r[0]) for r in rows] != list(range(1, nat + 1)):
        raise ValueError(f"no complete force table in {directory}/pw.out")
    return np.array([[float(v) for v in r[1:]] for r in rows]) * RY_TO_EV / BOHR_A


def read_symmetry(directory: Path) -> dict:
    """Number of symmetry operations and the dense FFT grid printed by pw.x (None when absent)."""
    text = (Path(directory) / "pw.out").read_text(errors="replace")
    sym, fft = _SYMMETRY.search(text), _DENSE_FFT.search(text)
    identity_only = "No symmetry found" in text
    return {"symmetry_operations": int(sym.group(1)) if sym else (1 if identity_only else None),
            "dense_fft": [int(v) for v in fft.groups()] if fft else None}


_POSITIONS = re.compile(r"^ATOMIC_POSITIONS\s*[({]?\s*(\w+)", re.M)


def read_positions(directory: Path, reference: Atoms) -> Atoms:
    """Last ATOMIC_POSITIONS block of pw.out (the relaxed geometry), as a copy of reference.

    Each atom is unwrapped to the periodic image closest to its reference position, so that two
    endpoints built from the same reference can be joined by a straight NEB path. Falls back to the
    pw.in positions when pw.out prints none (relaxation converged at the first step).
    """
    from ase.geometry import find_mic

    directory = Path(directory)
    atoms = reference.copy()
    nat = len(atoms)
    for name in ("pw.out", "pw.in"):
        text = (directory / name).read_text(errors="replace")
        blocks = list(_POSITIONS.finditer(text))
        if blocks:
            break
    else:
        raise ValueError(f"no ATOMIC_POSITIONS in {directory}")
    match = blocks[-1]
    unit = match.group(1).lower()
    lines = text[match.end():].splitlines()[1:nat + 1]
    symbols = [line.split()[0] for line in lines]
    xyz = np.array([[float(v) for v in line.split()[1:4]] for line in lines])
    if len(lines) != nat or symbols != atoms.get_chemical_symbols():
        raise ValueError(f"positions in {directory} do not match the reference atoms")
    if unit == "angstrom":
        pass
    elif unit == "bohr":
        xyz = xyz * BOHR_A
    elif unit == "crystal":
        xyz = xyz @ atoms.cell.array
    else:
        raise ValueError(f"unsupported ATOMIC_POSITIONS unit {unit!r} in {directory}")
    shift, _ = find_mic(xyz - reference.positions, atoms.cell, pbc=True)
    atoms.positions = reference.positions + shift
    return atoms
