"""Stand-in for pw.x and neb.x with known energies, for end-to-end tests of step 3 (no physics).

usage: fake_qe.py pw|neb ... -in|-inp FILE      run in the directory of the input, writes to stdout
The energy depends on the directory name and the k-mesh; DENSE is added to every barrier on other meshes than 4.
"""
import re
import sys
from pathlib import Path

RY = 13.605693122994
BOHR = 0.529177210903
BARRIER = {"w0": 0.60, "w1": 0.50, "w2": 0.55, "w3_2nn": 0.65, "w3_3nn": 0.66, "w3_4nn": 0.64}
FINAL = {"w3_2nn": 0.04, "w3_3nn": 0.05, "w3_4nn": 0.06}      # final minus initial state
DENSE = 0.02
PERFECT, E_F, E_B, MU_AL = -58000.0, 0.64, -0.05, -58000.0 / 108
SUB = PERFECT - 100.0
E_VAC = 107 / 108 * PERFECT + E_F
E_PAIR = SUB + E_VAC - PERFECT + E_B


def energy(name, mesh):
    shift = 0.0 if mesh == 4 else DENSE
    jump = name.replace("_saddle", "").replace("_check", "").replace("_final", "")
    if name == "perfect":
        return PERFECT
    if name == "si_sub":
        return SUB
    if name == "pure_vacancy":
        return E_VAC + (0.01 if mesh == 10 else 0.0)
    if name == "si_v_1nn":
        return E_PAIR
    if name.endswith("_final"):
        return E_PAIR + FINAL[jump]
    start = E_VAC if jump == "w0" else E_PAIR
    return start + BARRIER[jump] + shift - (0.0075 if name.endswith("_check") else 0.0)


def positions(text):
    out = []
    for block in text.split("ATOMIC_POSITIONS")[1:]:
        rows = []
        for line in block.splitlines()[1:]:
            w = line.split()
            if len(w) < 4 or w[0] not in ("Al", "Si"):
                break
            rows.append((w[0], [float(v) for v in w[1:4]]))
        out.append(rows)
    return out


def pw(text, name):
    mesh = int(re.search(r"K_POINTS automatic\s+(\d+)", text).group(1))
    rows = positions(text)[0]
    push = [(0.0, 0.0, 0.0)] * len(rows)
    if name.endswith("_check"):            # force on the displaced mover, read from the relaxed saddle
        ref = positions(Path("..", name[:-6], "pw.out").read_text())[-1]
        push = [tuple(1.5 * (x - y) * BOHR / RY for x, y in zip(r[1], s[1])) for r, s in zip(rows, ref)]
    print(f"     number of atoms/cell      = {len(rows):12d}\n      8 Sym. Ops., with inversion, found\n"
          "     Dense  grid:   754013 G-vectors     FFT dimensions: ( 120, 120, 120)\n"
          f"!    total energy              = {energy(name, mesh) / RY:17.8f} Ry\n"
          "     Forces acting on atoms (cartesian axes, Ry/au):\n")
    for i, f in enumerate(push):
        print(f"     atom {i + 1:4d} type  1   force = {f[0]:14.8f}{f[1]:14.8f}{f[2]:14.8f}")
    print("\nATOMIC_POSITIONS (angstrom)")
    for s, p in rows:
        print(s, *(f"{x:.10f}" for x in p))
    print("     bfgs converged in   5 scf cycles\n     JOB DONE.")


def neb(text, jump):
    if re.search(r"tprnfor\s*=\s*\.true\.", text):
        sys.exit(139)                      # the real neb.x 7.3.1 crashes: forces written before they exist
    n = int(re.search(r"num_of_images = (\d+)", text).group(1))
    first, last = positions(text)
    top = n // 2
    e = [E_PAIR + BARRIER[jump] * (i / top) if i <= top else
         E_PAIR + BARRIER[jump] + (FINAL.get(jump, 0.0) - BARRIER[jump]) * (i - top) / (n - 1 - top) for i in range(n)]
    out = "RESTART INFORMATION\n       9\n     150\n       0\nNUMBER OF IMAGES\n"
    out += f"{n:4d}\nAPPLY CONSTANT BIAS\nF\nENERGIES, POSITIONS AND GRADIENTS\n"
    for i in range(n):
        out += f"Image: {i + 1:4d}\n  {e[i] / (2 * RY):18.10f}\n"
        for (_, p), (_, q) in zip(first, last):
            x = [(a + (b - a) * i / (n - 1)) / BOHR for a, b in zip(p, q)]
            out += "".join(f"  {v:18.12f}" for v in x + [0.0] * 3) + ("  1  1  1" if i == 0 else "") + "\n"
    Path("neb.path").write_text(out)
    print(f"     activation energy (->) = {max(e) - e[0]:10.6f} eV\n     activation energy (<-) = {max(e) - e[-1]:10.6f} eV\n")
    print("     image        energy (eV)        error (eV/A)        frozen\n")
    for i, x in enumerate(e):
        print(f"     {i + 1:5d}    {x:15.7f}          {0.0123:10.6f}            {'T' if i in (0, n - 1) else 'F'}")
    print(f"\n     climbing image = {top + 1:2d}\n\n     neb: convergence achieved in   9 iterations\n\n   JOB DONE.")


if __name__ == "__main__":
    source = Path(sys.argv[-1]).read_text()
    (pw if "pw" in sys.argv[1] else neb)(source, Path.cwd().name)
