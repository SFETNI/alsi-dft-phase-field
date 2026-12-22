"""python tests_kks.py <KKS repository>: without step_limit our solver copy equals the original bit by bit.

Each copy runs in its own process (numba fails at times when two copies of a module are loaded in one process), with
its own temporary numba cache, so that nothing is written into the KKS repository.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def run(root, out):
    """25 steps on a 64 x 64 cell with the pf_kks package found in root."""
    sys.path.insert(0, root)
    from pf_kks import config, microstructure, solver
    cfg = config.load_config(root + "/configs/reproducible_run.toml", nx=64, ny=64, n_steps=25, fft_threads=1, n_map_saves=2,
                             fft_backend="numpy")
    ox, oy, oz, r = microstructure.load_precipitates(root + "/data/inputs/micro_final.npz")
    start = microstructure.place_precipitates(64, 64, 1, cfg.dx, cfg.dy, cfg.dz, cfg.x_matrix, cfg.x_precipitate, r, ox, oy, oz)
    with tempfile.TemporaryDirectory() as d:
        res = solver.run(cfg, *start, out_dir=d, base_dir=root + "/configs", write_logs=False, verbose=False)
    np.savez(out, eta=res.eta, X=res.X, time=np.asarray(res.history["time"]), start=start[0], source=solver.__file__)


def main():
    roots = [str(Path(__file__).resolve().parent / "model"), str(Path(sys.argv[1]).resolve())]
    with tempfile.TemporaryDirectory() as d:
        jobs = [subprocess.Popen([sys.executable, "-B", __file__, "--run", r, f"{d}/{i}.npz"],
                                 env={**os.environ, "NUMBA_CACHE_DIR": f"{d}/cache{i}"}) for i, r in enumerate(roots)]
        assert [j.wait() for j in jobs] == [0, 0], "a run failed"
        a, b = (dict(np.load(f"{d}/{i}.npz")) for i in (0, 1))
    assert str(a["source"]) != str(b["source"]), "the same solver ran twice"
    assert not np.array_equal(a["eta"], a["start"]), "nothing happened in the run"
    for k in ("eta", "X", "time"):
        assert np.array_equal(a[k], b[k]), k
    print("identical:", a["source"], "and", b["source"])


if __name__ == "__main__":
    if sys.argv[1] == "--run":
        run(*sys.argv[2:])
    else:
        main()
