import importlib.util
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from ase.build import bulk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from alsi_dft import diffusion, neb, qe  # noqa: E402
import fake_qe  # noqa: E402
from test_inputs import fake_pseudo_dir  # noqa: E402

A = 4.039
STEP1 = {"ecutwfc_Ry": 30.0, "chosen": {"kpts_primitive_fcc": 20, "degauss_Ry": 0.02},
         "eos": {"PBE_Al": {"a0_A": A}, "PBE_Si": {"a0_A": 5.470}}}
SHELL_DIST = {1: A / 2 ** 0.5, 2: A, 3: A * 1.5 ** 0.5, 4: A * 2 ** 0.5}


def load_step3():
    spec = importlib.util.spec_from_file_location("neb3", ROOT / "workflows" / "03_neb.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def vacancy_position(atoms, n=3):
    """The perfect-lattice site with no atom on it."""
    perfect = bulk("Al", "fcc", a=A, cubic=True).repeat((n, n, n))
    for p in perfect.positions:
        d = np.linalg.norm(atoms.positions - p, axis=1)
        if d.min() > 0.5:
            return p
    raise AssertionError("no vacancy")


def mic_dist(atoms, p, q):
    from ase.geometry import find_mic
    return float(find_mic(np.asarray(p) - np.asarray(q), atoms.cell, pbc=True)[1])


def test_endpoint_geometry_of_each_jump():
    s3 = load_step3()
    for jump, (solute, _, shell) in s3.JUMPS.items():
        ini, fin, info = s3.endpoints(A, 3, jump)
        assert len(ini) == len(fin) == 107
        assert ini.get_chemical_symbols() == fin.get_chemical_symbols()
        m = info["mover_index"]
        moved = np.linalg.norm(fin.positions - ini.positions, axis=1)
        assert abs(moved[m] - A / 2 ** 0.5) < 1e-9          # one first-neighbour hop
        assert (np.delete(moved, m) < 1e-9).all()             # nothing else moves
        v0, v1 = vacancy_position(ini), vacancy_position(fin)
        assert abs(mic_dist(ini, fin.positions[m], v0)) < 1e-9   # mover lands on the old vacancy
        assert abs(mic_dist(ini, ini.positions[m], v1)) < 1e-9   # and leaves the new one behind
        nsi = ini.get_chemical_symbols().count("Si")
        if not solute:
            assert nsi == 0
            continue
        assert nsi == 1
        si = ini.get_chemical_symbols().index("Si")
        assert abs(mic_dist(ini, ini.positions[si], v0) - SHELL_DIST[1]) < 1e-9
        assert abs(mic_dist(fin, fin.positions[si], v1) - SHELL_DIST[shell]) < 1e-9
        assert (info["mover"] == "Si") == (jump == "w2")


CUBIC = [np.array([[s[i] * (p[i] == j) for j in range(3)] for i in range(3)])
         for p in itertools.permutations(range(3)) for s in itertools.product((1, -1), repeat=3)]


def point_operations(atoms):
    """Number of cubic point operations about the origin that map the cell onto itself."""
    def key(frac):
        return {(int(z),) + tuple(int(v) for v in np.rint((x % 1) * 1e5) % 100000)
                for z, x in zip(atoms.numbers, frac)}
    frac = atoms.positions / atoms.cell[0, 0]
    reference = key(frac)
    return sum(key(frac @ op.T) == reference for op in CUBIC)


def test_symmetric_saddles():
    s3 = load_step3()
    for n in (3, 4):
        for jump, expected in s3.SYMMETRIC.items():
            atoms, along, info = s3.saddle_guess(A, n, jump)
            ini, fin, _ = s3.endpoints(A, n, jump)
            m = info["mover_index"]
            assert point_operations(atoms) == expected, jump
            assert atoms[m].symbol == ("Si" if jump == "w2" else "Al")
            back = atoms.positions - np.array(info["origin_shift_A"])
            assert np.allclose(np.delete(back, m, 0), np.delete(ini.positions, m, 0))
            assert np.allclose(back[m], (ini.positions[m] + fin.positions[m]) / 2)
            assert np.allclose(along * info["hop_length_A"], fin.positions[m] - ini.positions[m])
            # the shift is a whole number of grid points when the grid is divisible by 4 n
            steps = np.array(info["origin_shift_A"]) / (A / 4)
            assert np.allclose(steps, np.rint(steps))
            # the displaced mover leaves the symmetric position along the jump only
            moved = s3.displaced(atoms, m, along).positions - atoms.positions
            assert abs(moved[m] @ along - s3.CHECK_STEP) < 1e-12 and abs(np.abs(moved).sum() - np.abs(moved[m]).sum()) < 1e-12
            assert point_operations(s3.displaced(atoms, m, along)) == expected // 2
    assert set(s3.SYMMETRIC) == {j for j in s3.JUMPS if not j.startswith("w3")}


REAL = ROOT / "results" / "2026-12-12" / "runs" / "02_point_defects" / "PBE" / "n3_ec30"


@pytest.mark.skipif(not REAL.exists(), reason="step-2 outputs are not part of the bundle")
def test_readers_on_real_pw_output():
    sym = qe.read_symmetry(REAL / "si_vac_1nn")
    assert sym == {"symmetry_operations": 4, "dense_fft": [120, 120, 120]}
    assert qe.read_symmetry(REAL / "vacancy")["symmetry_operations"] == 48
    f = qe.read_forces(REAL / "si_vac_1nn")
    assert f.shape == (107, 3) and np.abs(f.sum(0)).max() < 1e-3
    limit = 5e-4 * qe.RY_TO_EV / qe.BOHR_A                # relaxed to the step-2 threshold
    assert 0 < np.abs(f).max() < limit


def test_dissociation_shells_cover_all_jumps_from_1nn():
    # the 12 neighbours of a 1NN vacancy: the Si, 4 common 1NN sites (w1), then 2 + 4 + 1 dissociative
    fcc = [np.array(v) for v in ((1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0), (1, 0, 1), (1, 0, -1),
                                 (-1, 0, 1), (-1, 0, -1), (0, 1, 1), (0, 1, -1), (0, -1, 1), (0, -1, -1))]
    shell_of = {2: 1, 4: 2, 6: 3, 8: 4}          # |r|^2 in (a/2)^2 -> neighbour shell
    v = np.array((1, 1, 0))
    counts = {}
    for d in fcc:
        r2 = int((v + d) @ (v + d))
        counts[shell_of.get(r2, 0)] = counts.get(shell_of.get(r2, 0), 0) + 1
    assert counts == {0: 1, 1: 4, 2: 2, 3: 4, 4: 1}
    assert {s: c for s, c in counts.items() if s > 1} == diffusion.SHELL_MULTIPLICITY
    s3 = load_step3()
    for jump, (_, x, shell) in s3.JUMPS.items():
        assert int((np.array(x) - v) @ (np.array(x) - v)) == 2 or jump in ("w0", "w2")


def test_neb_input_content(tmp_path):
    s3 = load_step3()
    pseudo = fake_pseudo_dir(tmp_path / "pseudo")
    ini, fin, info = s3.endpoints(A, 3, "w2")
    s = qe.Settings(kpts=(4, 4, 4), degauss=0.02, extra={"control": {"tstress": False}})
    text = neb.write_input(ini, fin, tmp_path / "neb", s, pseudo, nimages=7, path_thr=0.05).read_text()
    for key in ("BEGIN_PATH_INPUT", "string_method = 'neb'", "CI_scheme = 'auto'", "num_of_images = 7",
                "restart_mode = 'from_scratch'", "path_thr = 0.05", "opt_scheme = 'broyden'", "BEGIN_ENGINE_INPUT", "FIRST_IMAGE",
                "LAST_IMAGE", "END_POSITIONS", "END_ENGINE_INPUT", "'mv'", "4 4 4", "Si.fake.UPF"):
        assert key in text, key
    assert text.count("ATOMIC_POSITIONS") == 2 and "nat              = 107" in text
    assert "tstress          = .false." in text and "&FCP" not in text
    # neb.x 7.3.1 segfaults on the first image with tprnfor
    assert "tprnfor          = .false." in text
    assert "tprnfor          = .false." in neb.input_text(ini, fin, qe.Settings(kpts=(4, 4, 4)), pseudo)[0]
    assert text.startswith("BEGIN\n") and text.endswith("END\n")
    first = text.split("FIRST_IMAGE")[1].split("LAST_IMAGE")[0].splitlines()[2:]
    last = text.split("LAST_IMAGE")[1].split("END_POSITIONS")[0].splitlines()[2:]
    assert len(first) == len(last) == 107
    assert [i for i, (p, q) in enumerate(zip(first, last)) if p != q] == [info["mover_index"]]


def neb_out(energies, converged=True, iterations=17, start=1):
    """neb.x output in the formats of the QE 7.3.1 sources (path_formats.f90, write_output, check_exit)."""
    n = len(energies)

    def block(iteration, e, error):
        top = max(e)
        rows = "\n".join(f"     {i + 1:5d}    {x:15.7f}          {error + 0.001 * i:10.6f}            "
                         f"{'T' if i in (0, n - 1) else 'F'}" for i, x in enumerate(e))
        return (f"\n     {'-' * 30} iteration {iteration:3d} {'-' * 30}\n\n"
                + "".join(f"     cpu = {i % 3:2d}   tcpu = {812.6 * iteration + i:8.1f}    self-consistency for image {i + 1:3d}\n"
                          for i in range(n))
                + f"\n     activation energy (->) = {top - e[0]:10.6f} eV\n"
                  f"     activation energy (<-) = {top - e[-1]:10.6f} eV\n\n"
                  "     image        energy (eV)        error (eV/A)        frozen\n\n" + rows
                + f"\n\n     climbing image = {e.index(top) + 1:2d}\n\n"
                  "     path length          =  5.399 bohr\n     inter-image distance =  0.900 bohr\n")

    body = ("\n     Program NEB v.7.3.1 starts on 12Dec2026 at 10:00:00\n"
            f"\n     num_of_images                 =   {n}\n"
            + block(start, [x + 0.2 * (0 < i < n - 1) for i, x in enumerate(energies)], 0.9)
            + block(iterations, energies, 0.0123) + f"\n     {'-' * 75}\n\n")
    if converged:
        body += f"\n     neb: convergence achieved in {iterations:3d} iterations\n"
    else:
        body += "\n     neb: reached the maximum number of steps\n"
    return body + "\n=" + "-" * 78 + "=\n   JOB DONE.\n=" + "-" * 78 + "=\n"


E7 = [-6123.4567890, -6123.40, -6123.10, -6122.8567890, -6123.15, -6123.38, -6123.4067890]


def finished_neb(directory, text):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "neb.in").write_text("BEGIN\nEND\n")
    (directory / "neb.out").write_text(text)
    (directory / "neb.in.sha256").write_text(neb._input_digest(directory) + "\n")


def test_neb_parser_on_fake_output(tmp_path):
    finished_neb(tmp_path, neb_out(E7))
    r = neb.read_result(tmp_path)
    assert abs(r["barrier_forward_eV"] - 0.6) < 1e-9 and abs(r["barrier_reverse_eV"] - 0.55) < 1e-9
    assert r["image_energies_eV"] == E7 and r["highest_image"] == 4 and r["climbing_image"] == 4
    assert abs(r["printed_activation_forward_eV"] - 0.6) < 1e-6 and r["iterations"] == 17
    assert r["converged"] and neb.is_done(tmp_path)


def test_neb_done_check_rejects_unconverged_changed_unstamped(tmp_path):
    finished_neb(tmp_path / "a", neb_out(E7, converged=False))
    assert not neb.is_done(tmp_path / "a")
    finished_neb(tmp_path / "b", neb_out(E7))
    (tmp_path / "b" / "neb.in").write_text("BEGIN\n! changed\nEND\n")
    assert not neb.is_done(tmp_path / "b")
    finished_neb(tmp_path / "c", neb_out(E7))
    (tmp_path / "c" / "neb.in.sha256").unlink()
    assert not neb.is_done(tmp_path / "c")


def test_neb_run_stamps_skips_and_refuses_unconverged(tmp_path):
    fake = tmp_path / "fake_neb.py"
    fake.write_text("import sys\nsrc = sys.argv[1]\nsys.stdout.write(open(src).read())\n"
                    "open(src + '.calls', 'a').write('x')\n")
    for name, text in (("good", neb_out(E7)), ("bad", neb_out(E7, converged=False))):
        (tmp_path / f"{name}.txt").write_text(text)
    command = f"{Path(sys.executable).as_posix()} {fake.as_posix()} "
    d = tmp_path / "run"
    d.mkdir()
    (d / "neb.in").write_text("BEGIN\nEND\n")
    neb.run(d, command + (tmp_path / "good.txt").as_posix())
    assert neb.is_done(d)
    neb.run(d, command + (tmp_path / "good.txt").as_posix())        # done: not run again
    assert (tmp_path / "good.txt.calls").read_text() == "x"
    (d / "neb.in").write_text("BEGIN\n! new input\nEND\n")
    try:
        neb.run(d, command + (tmp_path / "bad.txt").as_posix())
    except RuntimeError:
        pass
    else:
        raise AssertionError("unconverged NEB accepted")
    assert not (d / "neb.in.sha256").exists() and not neb.is_done(d)


PATH_IMAGES, PATH_NAT = 5, 2


def path_file(images=PATH_IMAGES, iteration=3):
    """neb.path as written by write_restart of QE 7.3.1 (broyden: no velocities)."""
    text = f"RESTART INFORMATION\n{iteration:8d}\n{150:8d}\n{0:8d}\nNUMBER OF IMAGES\n{images:4d}\n"
    text += "APPLY CONSTANT BIAS\nF\nENERGIES, POSITIONS AND GRADIENTS\n"
    for i in range(images):
        text += f"Image: {i + 1:4d}\n  {-450.0:18.10f}\n" + ("  0.0" * 6 + "  1" * 3 * (i == 0) + "\n") * PATH_NAT
    return text


def fake_neb(tmp_path):
    """A stand-in for neb.x: logs the input it was given, writes neb.path, then stops or converges."""
    script = tmp_path / "fake_neb_restart.py"
    (tmp_path / "good.txt").write_text(neb_out(E7))
    (tmp_path / "path.txt").write_text(path_file())
    script.write_text(
        "import sys, pathlib\n"
        f"here = pathlib.Path({str(tmp_path)!r})\n"
        "src = sys.argv[sys.argv.index('-inp') + 1]\n"
        "print('input', src)\n"
        "open(here / 'calls.txt', 'a').write(src + '\\n')\n"
        "pathlib.Path('neb.path').write_text((here / 'path.txt').read_text())\n"
        "if (here / 'finish').exists():\n"
        "    print((here / 'good.txt').read_text())\n"
        "else:\n"
        "    sys.exit(1)\n")
    return f"{Path(sys.executable).as_posix()} {script.as_posix()}"


def test_interrupted_neb_continues_from_its_path(tmp_path):
    command, d = fake_neb(tmp_path), tmp_path / "run"
    d.mkdir()
    text = f"BEGIN\n&PATH\n restart_mode = 'from_scratch'\n num_of_images = {PATH_IMAGES}\n/\n nat = {PATH_NAT}\nEND\n"
    (d / "neb.in").write_text(text)

    def calls():
        return (tmp_path / "calls.txt").read_text().split()

    with pytest.raises(RuntimeError):
        neb.run(d, command)                                  # first start, stopped early
    assert calls() == ["neb.in"] and not neb.is_done(d)
    # killed while neb.path was being written: the last complete copy in tmp/ is used
    assert (d / "tmp").is_dir()                             # created before neb.x starts
    (d / "tmp" / "neb.path2").write_text(path_file(iteration=2))
    (d / "neb.path").write_text(path_file()[:150])
    with pytest.raises(RuntimeError):
        neb.run(d, command)
    assert calls() == ["neb.in", "neb_restart.in"]
    restart = (d / "neb_restart.in").read_text()
    assert "restart_mode = 'restart'" in restart
    assert restart.replace("'restart'", "'from_scratch'") == text   # nothing else differs
    (tmp_path / "finish").write_text("")
    neb.run(d, command)
    assert calls()[-1] == "neb_restart.in" and neb.is_done(d)
    assert (d / "neb.out.1").exists() and (d / "neb.out.2").exists()  # earlier outputs kept
    # a path of another input is put aside and not reused
    (d / "neb.in").write_text(text.replace("END", "! changed\nEND"))
    neb.run(d, command)
    assert calls()[-1] == "neb.in" and (d / "old_neb.path.1").exists()
    assert (d / "tmp" / "old_neb.path2.1").exists()


def test_read_positions_unwraps_relaxed_atoms(tmp_path):
    ref = bulk("Al", "fcc", a=A, cubic=True)
    ref.positions[0] = (-0.01, 0.0, 0.0)          # just outside the cell
    (tmp_path / "pw.out").write_text(
        "ATOMIC_POSITIONS (angstrom)\nAl 9 9 9\nAl 9 9 9\nAl 9 9 9\nAl 9 9 9\n\n"
        "Begin final coordinates\n\nATOMIC_POSITIONS (angstrom)\n"
        f"Al {A - 0.02:.6f} 0.0 0.0\nAl 0.01 2.0195 2.0195\nAl 2.0195 0.0 2.0195\nAl 2.0195 2.0195 0.0\n"
        "End final coordinates\n")
    got = qe.read_positions(tmp_path, ref)
    assert np.allclose(got.positions[0], (-0.02, 0, 0)) and np.allclose(got.positions[1], (0.01, 2.0195, 2.0195))


def test_manning_F_and_correlation_factor_limits():
    assert abs(float(diffusion.manning_F(0.0)) - 1.0) < 1e-12
    assert abs(float(diffusion.manning_F(1e12)) - 2 / 7) < 1e-9
    x = np.logspace(-3, 3, 50)
    assert (np.diff(diffusion.manning_F(x)) < 0).all()
    # w2 -> 0: the solute jump is uncorrelated; w2 -> inf: it is undone at once
    assert abs(float(diffusion.f_solute(1, 1, 1e-12, 1, 1)) - 1.0) < 1e-9
    assert float(diffusion.f_solute(1, 1, 1e12, 1, 1)) < 1e-9
    assert abs(diffusion.f0_fcc() - float(diffusion.f_solute(2, 2, 2, 2, 2))) < 1e-15


def mc_correlation(w0, w1, w2, w3, w4, walkers=20000, steps=300, seed=7):
    """Independent check: f = 1 + 2 <d0 . (later solute displacement)> / d0^2 from vacancy random walks
    around one solute on the fcc lattice (units a/2), with the five-frequency jump rates.
    r = vacancy - solute; the rates depend on r only, and only near the solute."""
    nn = np.array([(1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0), (1, 0, 1), (1, 0, -1),
                   (-1, 0, 1), (-1, 0, -1), (0, 1, 1), (0, 1, -1), (0, -1, 1), (0, -1, -1)])
    box = 3
    cum = np.tile(np.arange(1, 13) / 12.0, (2 * box + 1,) * 3 + (1,))
    for r in np.ndindex(*(2 * box + 1,) * 3):
        r = np.array(r) - box
        t2 = ((r + nn) ** 2).sum(1)
        v1, t1 = (r @ r) == 2, t2 == 2
        rates = np.where(v1 & t1, w1, np.where(v1, w3, np.where(t1, w4, w0))).astype(float)
        rates[t2 == 0] = w2
        cum[tuple(r + box)] = np.cumsum(rates) / rates.sum()
    rng = np.random.default_rng(seed)
    d0 = nn[rng.integers(12, size=walkers)]
    r, disp = -d0, np.zeros((walkers, 3), int)
    uniform = np.arange(1, 13) / 12.0
    for _ in range(steps):
        inside = (np.abs(r) <= box).all(1)
        c = np.where(inside[:, None], cum[tuple(np.clip(r + box, 0, 2 * box).T)], uniform)
        k = np.minimum((rng.random(walkers)[:, None] > c).sum(1), 11)
        new = r + nn[k]
        hit = (new == 0).all(1)               # exchange with the solute
        disp[hit] += r[hit]
        r = np.where(hit[:, None], -r, new)
    return 1 + 2 * (d0 * disp).sum(1).mean() / 2.0


def test_correlation_factor_matches_random_walk():
    # f0 (all frequencies equal) and two solute cases; Manning's F is a fit, the walk is truncated
    for w in ((1, 1, 1, 1, 1), (1, 1, 5, 1, 1), (1, 1, 3, 1, 4)):
        assert abs(mc_correlation(*w) - float(diffusion.f_solute(*w))) < 0.03, w
    assert 0.775 < diffusion.f0_fcc() < 0.785


def test_arrhenius_fit_recovers_synthetic_values():
    T = np.linspace(500, 900, 41)
    fit = diffusion.arrhenius_fit(T, 2.5e-5 * np.exp(-1.3 / (diffusion.K_B * T)))
    assert abs(fit["D0_m2_s"] / 2.5e-5 - 1) < 1e-9 and abs(fit["Q_eV"] - 1.3) < 1e-9
    assert abs(fit["Q_kJ_mol"] - 1.3 * 96.48533212) < 1e-6 and fit["max_rel_deviation"] < 1e-9


EQUAL = {"w0": 0.6, "w1": 0.6, "w2": 0.6, "w3": {2: 0.6, 3: 0.6, 4: 0.6}, "w4": {2: 0.6, 3: 0.6, 4: 0.6}}


def test_equal_frequencies_give_self_diffusion():
    out = diffusion.analyse(EQUAL, A, E_f=0.7, E_b=0.0, nu=1e13)
    assert abs(out["Si"]["Q_eV"] - 1.3) < 1e-9 and abs(out["Al_self_diffusion"]["Q_eV"] - 1.3) < 1e-9
    assert abs(out["Si"]["D0_m2_s"] / out["Al_self_diffusion"]["D0_m2_s"] - 1) < 1e-9
    expected_d0 = (A * 1e-10) ** 2 * 1e13 * diffusion.f0_fcc()
    assert abs(out["Al_self_diffusion"]["D0_m2_s"] / expected_d0 - 1) < 1e-9
    assert abs(out["Al_self_diffusion"]["check_Q_minus_Ef_plus_Ew0_eV"]) < 1e-9
    assert "ASSUMPTION" in out["assumptions"]["attempt_frequency"]["status"]
    assert "ASSUMPTION" in out["assumptions"]["vacancy_formation_entropy_kB"]["status"]
    # formation entropy multiplies D0 by exp(S_f)
    s = diffusion.analyse(EQUAL, A, E_f=0.7, E_b=0.0, nu=1e13, S_f_kB=1.0)
    assert abs(s["Al_self_diffusion"]["D0_m2_s"] / out["Al_self_diffusion"]["D0_m2_s"] - np.e) < 1e-9


def test_detailed_balance_is_reported_not_forced():
    b = {"w0": 0.6, "w1": 0.5, "w2": 0.55, "w3": {2: 0.65, 3: 0.66, 4: 0.64}, "w4": {2: 0.6, 3: 0.61, 4: 0.59}}
    ok = diffusion.detailed_balance(b, E_b=-0.05, T=[500, 900])
    assert all(v["within_tolerance"] and abs(v["mismatch_eV"]) < 1e-12 for v in ok["per_shell"].values())
    assert all(abs(m) < 1e-9 for m in ok["effective_mismatch_eV"].values())
    off = diffusion.detailed_balance(b, E_b=-0.10, T=[500, 900], tol_eV=0.02)
    assert all(not v["within_tolerance"] and abs(v["mismatch_eV"] - 0.05) < 1e-12 for v in off["per_shell"].values())
    out = diffusion.analyse(b, A, E_f=0.7, E_b=-0.10)
    assert out["Si"]["Q_eV"] != out["Si_kinetic_binding"]["Q_eV"]     # both kept, neither overwritten
    # per-jump attempt frequencies (phonon hook) enter w4/w3
    nu = {"default": 1e13, "w4_2nn": 2e13, "w4_3nn": 2e13, "w4_4nn": 2e13}
    hook = diffusion.detailed_balance(b, E_b=-0.05, T=[500], nu=nu)
    assert abs(hook["effective_mismatch_eV"]["500"] + diffusion.K_B * 500 * np.log(2)) < 1e-9


def run_step3(tmp_path, *extra):
    pseudo = tmp_path / "pseudo"
    if not pseudo.exists():
        fake_pseudo_dir(pseudo)
    (tmp_path / "s1.json").write_text(json.dumps(STEP1))
    root = tmp_path / "runs"
    subprocess.run([sys.executable, str(ROOT / "workflows" / "03_neb.py"), "--root", str(root),
                    "--pseudo-dir", str(pseudo), "--step1", str(tmp_path / "s1.json"),
                    "--functional", "PBE", *extra], check=True, capture_output=True)
    return root / "PBE" / "n3"


def test_dry_run_writes_all_inputs(tmp_path):
    root = run_step3(tmp_path, "--dry-run")
    assert sorted(p.parent.name for p in (root / "endpoints").rglob("pw.in")) == [
        "pure_vacancy", "si_v_1nn", "w3_2nn_final", "w3_3nn_final", "w3_4nn_final"]
    assert sorted(p.parent.name for p in (root / "saddle").rglob("pw.in")) == [
        "w0", "w0_check", "w1", "w1_check", "w2", "w2_check"]
    assert sorted(p.parent.name for p in root.rglob("neb.in")) == ["w3_2nn", "w3_3nn", "w3_4nn"]
    for name in ("endpoints/si_v_1nn", "saddle/w0"):
        relax = (root / name / "pw.in").read_text()
        assert "'relax'" in relax and "forc_conv_thr" in relax and "4 4 4" in relax
        assert "tstress          = .false." in relax and "tprnfor          = .true." in relax
    assert "'scf'" in (root / "saddle" / "w1_check" / "pw.in").read_text()
    assert "num_of_images = 5" in (root / "neb" / "w3_3nn" / "neb.in").read_text()
    summary = json.loads((root / "summary.json").read_text())
    assert summary["sites"] == 108 and summary["barriers_eV"] is None
    one = run_step3(tmp_path / "one", "--dry-run", "--jumps", "w0", "--method", "neb")
    assert len(list(one.rglob("pw.in"))) == 2 and len(list(one.rglob("neb.in"))) == 1
    run_step3(tmp_path / "k", "--dry-run", "--kpts-prim", "30")
    dense = tmp_path / "k" / "runs" / "PBE" / "n3_k30"
    assert "6 6 6" in (dense / "endpoints" / "pure_vacancy" / "pw.in").read_text()
    assert not (tmp_path / "k" / "runs" / "PBE" / "n3").exists()


def test_job_scripts_match_the_workflow():
    job = (ROOT / "slurm" / "03_neb.sh").read_text()
    submit = (ROOT / "slurm" / "submit_03.sh").read_text()
    s3 = load_step3()
    assert "NEB_JUMPS=(" + " ".join(j for j in s3.JUMPS if j not in s3.SYMMETRIC) + ")" in job
    assert "--array=0-2" in submit and "--nodes=1" in job
    assert not [x for x in job.splitlines() if "$WS" in x and not x.startswith("#")]
    for stage in ("endpoints", "saddle", "neb", "dense"):
        assert f"STAGE={stage}" in submit and f"    {stage})" in job


def fake_relax(d, energy_Ry, atoms=None, forces=None, sym=8):
    """A finished pw.out for the pw.in in d."""
    nat = int((d / "pw.in").read_text().split("nat")[1].split("=")[1].split()[0])
    text = (f"     number of atoms/cell      = {nat:12d}\n     {sym:2d} Sym. Ops., with inversion, found\n"
            "     Dense  grid:   754013 G-vectors     FFT dimensions: ( 120, 120, 120)\n"
            f"!    total energy              = {energy_Ry:17.8f} Ry\n"
            "     Forces acting on atoms (cartesian axes, Ry/au):\n\n")
    f = np.zeros((nat, 3)) if forces is None else forces
    text += "".join(f"     atom {i + 1:4d} type  1   force = {x:14.8f}{y:14.8f}{z:14.8f}\n" for i, (x, y, z) in enumerate(f))
    if atoms is not None:
        text += "\nATOMIC_POSITIONS (angstrom)\n" + "".join(
            f"{s} {x:.10f} {y:.10f} {z:.10f}\n" for s, (x, y, z) in zip(atoms.get_chemical_symbols(), atoms.positions))
    (d / "pw.out").write_text(text + "     bfgs converged in   5 scf cycles\n     JOB DONE.\n")
    (d / "pw.in.sha256").write_text(qe._input_digest(d) + "\n")


def fake_saddle(root, jump, barrier, push=0.15, drift=0.0, e0=-100.0):
    """Finished saddle and check runs: push = force along the jump (eV/A) at the displaced position."""
    s3 = load_step3()
    atoms, along, info = s3.saddle_guess(A, 3, jump)
    m = info["mover_index"]
    atoms.positions[m] += drift * along
    fake_relax(root / "saddle" / jump, e0 + barrier / qe.RY_TO_EV, atoms, sym=s3.SYMMETRIC[jump])
    forces = np.zeros((len(atoms), 3))
    forces[m] = push * along / (qe.RY_TO_EV / qe.BOHR_A)
    fake_relax(root / "saddle" / f"{jump}_check", e0 + (barrier - 0.0075) / qe.RY_TO_EV,
               s3.displaced(atoms, m, along), forces)


def test_saddle_barrier_needs_both_checks(tmp_path):
    root = run_step3(tmp_path, "--dry-run")
    for name in ("pure_vacancy", "si_v_1nn"):
        fake_relax(root / "endpoints" / name, -100.0)
    fake_saddle(root, "w0", 0.58)
    fake_saddle(root, "w1", 0.50, push=-0.05)              # pushed back: a minimum, not a saddle
    fake_saddle(root, "w2", 0.45, drift=0.05)              # slid off the symmetric position
    s3 = load_step3()
    jumps = s3.collect(root, A, 3)["jumps"]
    w0 = jumps["w0"]["saddle"]
    assert w0["verified"] and abs(w0["barrier_eV"] - 0.58) < 1e-6 and w0["fft_grid_commensurate"]
    assert abs(w0["curvature_check"]["curvature_eV_A2"] + 1.5) < 1e-5 and w0["symmetry_operations"] == 8
    assert abs(w0["curvature_check"]["E_minus_saddle_eV"] + 0.0075) < 1e-6
    assert jumps["w0"]["barrier_from"] == "symmetric saddle"
    for jump in ("w1", "w2"):
        assert not jumps[jump]["saddle"]["verified"] and jumps[jump]["barrier_from"] is None
    # a check made for another saddle geometry does not count
    atoms, _, _ = s3.saddle_guess(A, 3, "w0")
    atoms.positions[5] += (0.02, 0, 0)
    fake_relax(root / "saddle" / "w0", -100.0 + 0.58 / qe.RY_TO_EV, atoms)
    assert not s3.collect(root, A, 3)["jumps"]["w0"]["saddle"]["verified"]


def test_collect_turns_finished_runs_into_diffusion(tmp_path):
    root = run_step3(tmp_path, "--dry-run")
    for d in (root / "endpoints").iterdir():
        fake_relax(d, -100.0)
    barriers = {"w0": 0.60, "w1": 0.50, "w2": 0.55, "w3_2nn": 0.65, "w3_3nn": 0.66, "w3_4nn": 0.64}
    for jump, eb in barriers.items():
        if not jump.startswith("w3"):
            fake_saddle(root, jump, eb)
            continue
        d = root / "neb" / jump
        (d / "neb.out").write_text(neb_out([-100.0, -99.9, -100.0 + eb, -99.95, -100.0 + 0.05]))
        (d / "neb.in.sha256").write_text(neb._input_digest(d) + "\n")
    s2 = {"results": [{"sites": 108, "ecutwfc_Ry": 30.0, "E_f_vacancy_eV": 0.7, "E_b_Si_V_1nn_eV": -0.05,
                       "kpts": [4, 4, 4], "energies_eV": {"vacancy": -100.0 * qe.RY_TO_EV - 0.001,
                                                           "si_vac_1nn": -100.0 * qe.RY_TO_EV}}]}
    (tmp_path / "s2.json").write_text(json.dumps(s2))
    before = sorted(p.as_posix() for p in root.rglob("*"))
    run_step3(tmp_path, "--stage", "collect", "--step2", str(tmp_path / "s2.json"))
    after = sorted(p.as_posix() for p in root.rglob("*"))
    assert set(after) - set(before) == {(root / "diffusion_relax_mesh.json").as_posix()}   # collect only reads
    assert "not complete" in json.loads((root / "summary.json").read_text())["diffusion"]
    summary = json.loads((root / "summary.json").read_text())
    b = summary["barriers_eV"]
    assert abs(b["w2"] - 0.55) < 1e-6 and abs(b["w3"]["3"] - 0.66) < 1e-9 and abs(b["w4"]["3"] - 0.61) < 1e-9
    db = summary["diffusion_relax_mesh"]["detailed_balance"]["per_shell"]
    assert all(v["within_tolerance"] for v in db.values())
    result = json.loads((root / "diffusion_relax_mesh.json").read_text())
    assert result["Si"]["Q_eV"] > 0 and result["assumptions"]["attempt_frequency"]["value_Hz"] == 1e13
    assert abs(summary["endpoint_minus_step2_eV"]["vacancy"] - 0.001) < 1e-6 and summary["shells_complete"]
    # step-2 energies at another k-mesh are refused
    s2["results"][0]["kpts"] = [6, 6, 6]
    (tmp_path / "s2.json").write_text(json.dumps(s2))
    run_step3(tmp_path, "--stage", "collect", "--step2", str(tmp_path / "s2.json"))
    assert "k-points" in json.loads((root / "summary.json").read_text())["diffusion_relax_mesh"]


OFFICIAL = """RESTART INFORMATION
       2
      50
       0
NUMBER OF IMAGES
   2
APPLY CONSTANT BIAS
F
ENERGIES, POSITIONS AND GRADIENTS
Image:    1
      -25.3317827379
      0.000000000000      0.000000000000      0.000000000000      0.000000000000      0.000000000000      0.000000000000  0  0  0
      5.411138430000      0.000000000000      3.110553670000      0.000000000000      0.000000000000      0.000437214278  0  0  1
Image:    2
      -25.3306325022
      0.000000000000      0.000000000000      0.000000000000      0.000000000000      0.000000000000      0.000000000000
      3.998240022894      3.998240022894      2.483718657923      0.000000000000      0.000000000000      0.000290415932
"""


def test_neb_path_units(tmp_path):
    # line format of the official QE 7.3.1 reference files: bohr and hartree
    (tmp_path / "neb.path").write_text(OFFICIAL)
    energies, images = neb.read_path(tmp_path, bulk("Al", "fcc", a=A).repeat((2, 1, 1)))
    assert abs(energies[0] + 689.3129) < 1e-3 and abs(energies[1] - energies[0] - 0.0313) < 1e-4
    assert np.allclose(images[1].positions[1], np.array([3.998240022894, 3.998240022894, 2.483718657923]) * 0.529177210903)
    (tmp_path / "neb.path").write_text(OFFICIAL[:-60])
    with pytest.raises(ValueError):
        neb.read_path(tmp_path, bulk("Al", "fcc", a=A).repeat((2, 1, 1)))


def test_whole_chain_recovers_the_known_energies(tmp_path, monkeypatch):
    fake = f"{Path(sys.executable).as_posix()} {(ROOT / 'tests' / 'fake_qe.py').as_posix()}"
    monkeypatch.setenv("PW_COMMAND", fake + " pw")
    monkeypatch.setenv("NEB_COMMAND", fake + " neb")
    si_sub = tmp_path / "si_sub"
    si_sub.mkdir()
    step2 = load_step3().step2
    atoms = step2.configurations(A, 3)["si_sub"][0]
    rows = "".join(f"{s} {x:.8f} {y:.8f} {z:.8f}\n" for s, (x, y, z) in zip(atoms.get_chemical_symbols(), atoms.positions))
    (si_sub / "pw.out").write_text("ATOMIC_POSITIONS (angstrom)\n" + rows)
    for stage in ("endpoints", "saddle", "neb"):
        root = run_step3(tmp_path, "--stage", stage)
    root = run_step3(tmp_path, "--stage", "dense", "--ef-kpts", "10", "--si-sub", str(si_sub))
    summary = json.loads((root / "summary.json").read_text())
    dense, coarse = summary["dense"], summary["barriers_eV"]
    assert sorted(dense["energies_eV"]) == sorted(
        ["perfect", "si_sub", "pure_vacancy", "si_v_1nn"] + [f"{j}_saddle" for j in fake_qe.BARRIER]
        + [f"{j}_final" for j in fake_qe.FINAL])
    assert dense["complete"] and dense["kpts"] == [8, 8, 8]
    assert abs(dense["E_f_vacancy_eV"] - fake_qe.E_F) < 1e-5 and abs(dense["E_b_Si_V_1nn_eV"] - fake_qe.E_B) < 1e-5
    assert abs(summary["E_f_vacancy_by_mesh_eV"]["10"] - fake_qe.E_F - 0.01) < 1e-5
    for jump, barrier in fake_qe.BARRIER.items():
        shell = {"w3_2nn": "2", "w3_3nn": "3", "w3_4nn": "4"}.get(jump)
        for source, extra in ((coarse, 0.0), (dense["barriers_eV"], fake_qe.DENSE)):
            got = source["w3"][shell] if shell else source[jump]
            assert abs(got - barrier - extra) < 1e-5, (jump, extra)
            if shell:
                assert abs(source["w4"][shell] - barrier - extra + fake_qe.FINAL[jump]) < 1e-5
    assert "disk_io          = 'nowf'" in (root / "dense_k8" / "w2_saddle" / "pw.in").read_text()
    result = json.loads((root / "diffusion.json").read_text())
    assert result["energies_from_kpts"] == [8, 8, 8] and abs(result["inputs"]["E_b_Si_V_1nn_eV"] - fake_qe.E_B) < 1e-5
    # the dense w3 saddle is the highest NEB image, not an endpoint
    s3 = load_step3()
    ini, fin, info = s3.endpoints(A, 3, "w3_3nn")
    top = qe.read_positions(root / "dense_k8" / "w3_3nn_saddle", ini)
    m = info["mover_index"]
    assert np.allclose(top.positions[m], (ini.positions[m] + fin.positions[m]) / 2, atol=1e-6)
    # everything is finished: a repeat runs nothing
    monkeypatch.setenv("PW_COMMAND", "does-not-exist")
    monkeypatch.setenv("NEB_COMMAND", "does-not-exist")
    for stage in ("endpoints", "saddle", "neb", "dense"):
        run_step3(tmp_path, "--stage", stage, "--ef-kpts", "10", "--si-sub", str(si_sub))
    # recompute with another attempt frequency from the step-3 summary alone
    out = tmp_path / "nu2.json"
    subprocess.run([sys.executable, "-m", "alsi_dft.diffusion", "--neb", str(root / "summary.json"), "--nu", "2e13",
                    "--out", str(out)], check=True, capture_output=True, cwd=ROOT / "src")
    assert abs(json.loads(out.read_text())["Si"]["D0_m2_s"] / result["Si"]["D0_m2_s"] - 2) < 1e-6
