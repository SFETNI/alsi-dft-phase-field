import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from ase.build import bulk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from alsi_dft import qe  # noqa: E402

FAKE = {"Al": {"filename": "Al.fake.UPF", "cutoff_wfc": 30.0, "cutoff_rho": 240.0},
        "Si": {"filename": "Si.fake.UPF", "cutoff_wfc": 30.0, "cutoff_rho": 240.0},
        "Fe": {"filename": "Fe.fake.UPF", "cutoff_wfc": 90.0, "cutoff_rho": 1080.0}}


def fake_pseudo_dir(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    for functional in ("PBE", "PBEsol"):
        (tmp_path / f"SSSP_{qe.SSSP_VERSION}_{functional}_efficiency.json").write_text(json.dumps(FAKE))
        (tmp_path / f"SSSP_{qe.SSSP_VERSION}_{functional}_efficiency").mkdir()
    return tmp_path


def test_input_uses_sssp_cutoffs_and_pseudos(tmp_path):
    pseudo = fake_pseudo_dir(tmp_path / "pseudo")
    atoms = bulk("Al", "fcc", a=4.04, cubic=True)
    atoms[0].symbol = "Si"
    path = qe.write_input(atoms, tmp_path / "calc", qe.Settings(kpts=(4, 4, 4)), pseudo)
    text = path.read_text()
    assert "ecutwfc" in text and "30" in text
    assert "ecutrho" in text and "240" in text
    assert "Al.fake.UPF" in text and "Si.fake.UPF" in text
    assert "4 4 4" in text
    assert "&FCP" not in text and "&RISM" not in text
    record = json.loads((tmp_path / "calc" / "settings.json").read_text())
    assert record["ecutwfc"] == 30.0 and record["ecutrho"] == 240.0


def test_fe_raises_cutoff_and_spin(tmp_path):
    pseudo = fake_pseudo_dir(tmp_path / "pseudo")
    atoms = bulk("Al", "fcc", a=4.04, cubic=True)
    atoms[0].symbol = "Fe"
    path = qe.write_input(atoms, tmp_path / "calc", qe.Settings(spin=True), pseudo)
    text = path.read_text().lower()
    assert "nspin" in text and "starting_magnetization" in text
    assert json.loads((tmp_path / "calc" / "settings.json").read_text())["ecutwfc"] == 90.0


def test_explicit_cutoff_overrides(tmp_path):
    pseudo = fake_pseudo_dir(tmp_path / "pseudo")
    qe.write_input(bulk("Al"), tmp_path / "c", qe.Settings(ecutwfc=45.0), pseudo)
    record = json.loads((tmp_path / "c" / "settings.json").read_text())
    assert record["ecutwfc"] == 45.0 and record["ecutrho"] == 360.0


def test_first_converged():
    spec = importlib.util.spec_from_file_location("conv", ROOT / "workflows" / "01_convergence.py")
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)
    values = {20: -1.0, 25: -1.0100, 30: -1.0105, 35: -1.0108, 40: -1.0109}
    assert conv.first_converged(values, 1e-3) == 25   # 25 is 0.9 meV from the reference
    assert conv.first_converged(values, 5e-4) == 30
    assert conv.first_converged({10: 0.0, 20: 0.5, 30: 0.0}, 1e-3) == 30


def test_convergence_dry_run_writes_all_inputs(tmp_path):
    pseudo = fake_pseudo_dir(tmp_path / "pseudo")
    root = tmp_path / "runs"
    subprocess.run([sys.executable, str(ROOT / "workflows" / "01_convergence.py"), "--root", str(root),
                    "--pseudo-dir", str(pseudo), "--dry-run"], check=True, capture_output=True)
    assert len(list(root.rglob("pw.in"))) == 9 + 18 + 2 * 2 * 7
    assert (root / "summary.json").exists()


PW_OUT = """
     number of atoms/cell      =            1
     unit-cell volume          =     111.3329 (a.u.)^3
     number of k points=   220  Methfessel-Paxton smearing, width (Ry)=  0.0200
                       cart. coord. in units 2pi/alat
     (list suppressed)
!    total energy              =     -39.48932153 Ry
     Total force =     0.000000     Total SCF correction =     0.000000
          total   stress  (Ry/bohr**3)                   (kbar)     P=      -10.44
     JOB DONE.
"""


def finished_run(tmp_path, out_text):
    (tmp_path / "pw.in").write_text("&CONTROL\n/\n")
    (tmp_path / "pw.out").write_text(out_text)
    (tmp_path / "pw.in.sha256").write_text(qe._input_digest(tmp_path) + "\n")


def test_read_result_without_kpoint_list(tmp_path):
    finished_run(tmp_path, PW_OUT)
    r = qe.read_result(tmp_path)
    assert r["natoms"] == 1 and r["scf_cycles"] == 1
    assert abs(r["energy_eV"] - (-39.48932153 * qe.RY_TO_EV)) < 1e-9
    assert abs(r["volume_A3"] - 111.3329 * qe.BOHR_A ** 3) < 1e-9
    assert r["pressure_kbar"] == -10.44 and r["total_force_Ry_bohr"] == 0.0
    assert qe.is_done(tmp_path)


def test_unconverged_run_is_not_done(tmp_path):
    finished_run(tmp_path, "     convergence NOT achieved after 100 iterations: stopping\n     JOB DONE.\n")
    assert not qe.is_done(tmp_path)


def test_changed_input_is_not_done(tmp_path):
    finished_run(tmp_path, PW_OUT)
    (tmp_path / "pw.in").write_text("&CONTROL\n   calculation = 'relax'\n/\n")
    assert not qe.is_done(tmp_path)


def test_unstamped_output_is_not_done(tmp_path):
    finished_run(tmp_path, PW_OUT)
    (tmp_path / "pw.in.sha256").unlink()
    assert not qe.is_done(tmp_path)


def test_fixed_occupations_have_no_smearing(tmp_path):
    pseudo = fake_pseudo_dir(tmp_path / "pseudo")
    text = qe.write_input(bulk("Si", "diamond", a=5.43), tmp_path / "c",
                          qe.Settings(occupations="fixed"), pseudo).read_text()
    assert "'fixed'" in text and "degauss" not in text and "smearing  " not in text


def test_unfinished_relaxation_is_not_done(tmp_path):
    (tmp_path / "pw.in").write_text("&CONTROL\n   calculation      = 'relax'\n/\n")
    (tmp_path / "pw.out").write_text(PW_OUT.replace("JOB DONE.", "The maximum number of steps has been reached.\n JOB DONE."))
    (tmp_path / "pw.in.sha256").write_text(qe._input_digest(tmp_path) + "\n")
    assert not qe.is_done(tmp_path)
    (tmp_path / "pw.out").write_text(PW_OUT.replace("JOB DONE.", "bfgs converged in  12 scf cycles\n JOB DONE."))
    assert qe.is_done(tmp_path)


def load_step2():
    spec = importlib.util.spec_from_file_location("pd", ROOT / "workflows" / "02_point_defects.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_supercell_kmesh_keeps_density():
    pd = load_step2()
    for n, expected in ((3, (4, 4, 4)), (4, (3, 3, 3))):
        cell = bulk("Al", "fcc", a=4.04, cubic=True).repeat((n, n, n))
        assert pd.kmesh(cell, 20, 4.04) == expected


def test_defect_configurations():
    pd = load_step2()
    c = pd.configurations(4.04, 3)
    assert len(c["perfect"][0]) == 108 and len(c["vacancy"][0]) == 107
    assert c["si_sub"][0].get_chemical_symbols().count("Si") == 1
    pair = c["si_vac_1nn"][0]
    assert len(pair) == 107 and pair[0].symbol == "Si"   # 106 Al + 1 Si on 108 sites
    # the removed site is a first neighbour: the Si atom now has 11 Al neighbours at a/sqrt(2)
    d = pair.get_distances(0, range(1, len(pair)), mic=True)
    assert (abs(d - 4.04 / 2 ** 0.5) < 1e-6).sum() == 11


def test_point_defects_dry_run(tmp_path):
    pseudo = fake_pseudo_dir(tmp_path / "pseudo")
    step1 = {"ecutwfc_Ry": 30.0, "chosen": {"kpts_primitive_fcc": 20, "degauss_Ry": 0.02},
             "eos": {"PBE_Al": {"a0_A": 4.039}, "PBE_Si": {"a0_A": 5.470}}}
    (tmp_path / "s1.json").write_text(json.dumps(step1))
    root = tmp_path / "runs"
    subprocess.run([sys.executable, str(ROOT / "workflows" / "02_point_defects.py"), "--root", str(root),
                    "--pseudo-dir", str(pseudo), "--step1", str(tmp_path / "s1.json"),
                    "--functional", "PBE", "--dry-run"], check=True, capture_output=True)
    inputs = sorted(p.parent.relative_to(root / "PBE").as_posix() for p in root.rglob("pw.in"))
    assert len(inputs) == 1 + 4 * 3     # Si reference + 4 configurations x (n3, n4, n3 at 40 Ry)
    relax = (root / "PBE" / "n3_ec30" / "vacancy" / "pw.in").read_text()
    assert "'relax'" in relax and "forc_conv_thr" in relax and "4 4 4" in relax
