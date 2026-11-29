"""Stage 2 as increments: once carbon is gone, is the change of composition per unit of oxygen
burned, between two oxygen levels, the same for every start at a fixed (rho, T)? If so, oxygen
burning is the universal oxygen clock plus a tabulated increment dX/dX_O(rho, T, X_O), applied to
whatever composition a cell holds (the iron group a spectator). Same starts and points as
qse_stages_check.py; prints, per oxygen interval, each start's L1 error when its change is
predicted from the C/O 50/50 start's increments.

    tools/burn/.venv/Scripts/python tools/burn/qse_deltas_check.py
"""
from multiprocessing import Pool

import numpy as np

from qse_stages_check import POINTS, STARTS, one

O_EDGES = [0.5, 0.3, 0.15, 0.05, 0.015, 0.005]


def levels(t, X):
    """X at the first time X_O falls below each edge, after carbon is gone (None if never)."""
    done = X[:, 1] < 0.01
    if not done.any():
        return None
    k0 = int(np.argmax(done))
    xo = np.where(np.arange(len(t)) >= k0, X[:, 2], 1.0)
    out = []
    for e in O_EDGES:
        k = int(np.argmax(xo < e))
        out.append(X[k] if xo[k] < e else None)
    return out


def main():
    from dagger import init
    from gen_data import workers
    jobs = [(r, T, n) for r, T in POINTS for n in STARTS]
    with Pool(min(workers(), len(jobs)), initializer=init) as pool:
        res = pool.map(one, jobs)
    by = {}
    for r, T, n, t, X in res:
        by.setdefault((r, T), {})[n] = levels(t, X)
    hdr = " ".join(f"{a:g}>{b:g}" for a, b in zip(O_EDGES, O_EDGES[1:]))
    for (r, T), runs in by.items():
        print(f"\n=== rho {r:.0e}  T9 {T / 1e9:.1f}   L1 error of the predicted change, per interval: {hdr}")
        ref = runs.get("co50")
        for n, lv in runs.items():
            if lv is None or ref is None:
                print(f"    {n:5s} (carbon never gone)")
                continue
            errs = []
            for i in range(len(O_EDGES) - 1):
                a, b, ra, rb = lv[i], lv[i + 1], ref[i], ref[i + 1]
                if a is None or b is None or ra is None or rb is None:
                    errs.append("   -  ")
                    continue
                inc = (rb - ra) / (ra[2] - rb[2])          # dX per unit oxygen burned, co50
                pred = a + inc * (a[2] - b[2])
                d = np.abs(pred - b)
                d[2] = 0
                errs.append(f"{d.sum():.4f}")
            print(f"    {n:5s} " + "  ".join(errs))


if __name__ == "__main__":
    main()
