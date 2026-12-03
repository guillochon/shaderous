"""Are carbon and oxygen burning paths at a fixed (rho, T)? (Townsley et al. 2016's first two stages;
the Kushnir feedback; docs/numerics.md, Hybrid step.) Constant-T burns (the reference network, screened) from very different
starts, compared across starts:

  carbon: k = -dX_C/dt / X_C^2 at matched X_C (one reaction, C12 + C12, would make it the same for
          every start), and the products per carbon burned (Delta X_i / -Delta X_C) up to that point;
  oxygen: once X_C < 0.01, -dX_O/dt at matched X_O, and the rest of the composition at matched X_O
          (L1 against the C/O 50/50 start's, over all species but O).

    tools/burn/.venv/Scripts/python tools/burn/qse_stages_check.py
"""
from multiprocessing import Pool

import numpy as np

import burner
from nse import A, _rhs_const_t

NAMES = list(burner.NAMES)
STARTS = {
    "co50": dict(c12=0.5, o16=0.5),
    "co30": dict(c12=0.3, o16=0.7),
    "co70": dict(c12=0.7, o16=0.3),
    "one": dict(o16=0.6, ne20=0.35, mg24=0.05),
    "heco": dict(he4=0.05, c12=0.475, o16=0.475),
    "sis": dict(si28=0.45, s32=0.2, ar36=0.05, ca40=0.05, o16=0.15, c12=0.05, ni56=0.05),
    "mix": dict(c12=0.25, o16=0.25, si28=0.3, s32=0.15, ni56=0.05),
}
POINTS = [(1e7, 2.0e9), (1e8, 1.8e9), (1e9, 1.5e9), (1e6, 2.5e9),
          (1e7, 3.5e9), (1e8, 3.0e9), (1e6, 4.0e9), (1e7, 4.5e9), (1e9, 3.0e9)]
C_LEVELS = [0.4, 0.2, 0.1, 0.03, 0.01]
O_LEVELS = [0.5, 0.3, 0.15, 0.05, 0.02, 0.005]


def one(args):
    from scipy.integrate import solve_ivp
    rho, T, name = args
    X0 = burner.composition(**STARTS[name])
    ts = np.concatenate([[0.0], np.logspace(-12, 4, 2400)])
    s = solve_ivp(_rhs_const_t, (0, ts[-1]), X0 / A, method="BDF", args=(rho, T), rtol=1e-8,
                  atol=1e-14, t_eval=ts)
    X = (np.maximum(s.y, 0) * A[:, None]).T
    X /= X.sum(axis=1, keepdims=True)
    return rho, T, name, s.t, X


def at(levels, x, t, X):
    """For each level: the first time x falls below it, the rate -dx/dt there, and X there."""
    out = []
    for lv in levels:
        k = int(np.argmax(x < lv))
        if x[k] >= lv or k == 0:
            out.append(None)
            continue
        rate = -(x[k] - x[k - 1]) / (t[k] - t[k - 1])
        out.append((t[k], rate, X[k]))
    return out


def main():
    from dagger import init
    from gen_data import workers
    jobs = [(rho, T, n) for rho, T in POINTS for n in STARTS]
    with Pool(min(workers(), len(jobs)), initializer=init) as pool:
        res = pool.map(one, jobs)
    by = {}
    for rho, T, n, t, X in res:
        by.setdefault((rho, T), {})[n] = (t, X)
    for (rho, T), runs in by.items():
        print(f"\n=== rho {rho:.0e}  T9 {T / 1e9:.1f}")
        # carbon: starts that hold carbon
        print("  carbon  k = -dXc/dt / Xc^2 at Xc = " + " ".join(f"{c:g}" for c in C_LEVELS)
              + " ;  products per carbon burned at Xc = 0.03 (He C O Ne Mg Si)")
        for n, (t, X) in runs.items():
            if X[0, 1] < 0.1:
                continue
            pts = at(C_LEVELS, X[:, 1], t, X)
            ks = ["   -   " if p is None else f"{p[1] / C_LEVELS[i] ** 2:.2e}"
                  for i, p in enumerate(pts)]
            p3 = pts[3]
            prod = ""
            if p3 is not None:
                d = (p3[2] - X[0]) / (X[0, 1] - p3[2][1])
                prod = " ".join(f"{v:+.2f}" for v in d[[0, 1, 2, 3, 4, 5]])
            tc = f"t(0.03) {p3[0]:.1e}" if p3 is not None else ""
            print(f"    {n:5s} " + " ".join(ks) + f"   {tc}  [{prod}]")
        # oxygen: after carbon is gone
        ref = None
        print("  oxygen  -dXo/dt at Xo = " + " ".join(f"{o:g}" for o in O_LEVELS)
              + " ;  L1 (all but O) against co50 at the same Xo")
        rows = {}
        for n, (t, X) in runs.items():
            done_c = X[:, 1] < 0.01
            if not done_c.any():
                continue
            k0 = int(np.argmax(done_c))
            pts = at(O_LEVELS, np.where(np.arange(len(t)) >= k0, X[:, 2], 1.0), t, X)
            rows[n] = (pts, t[k0], X[k0, 2])
        ref = rows.get("co50")
        for n, (pts, tc, xo) in rows.items():
            rs = ["   -   " if p is None else f"{p[1]:.2e}" for p in pts]
            l1 = []
            for i, p in enumerate(pts):
                if p is None or ref is None or ref[0][i] is None:
                    l1.append("  -  ")
                    continue
                d = np.abs(p[2] - ref[0][i][2])
                d[2] = 0
                l1.append(f"{d.sum():.3f}")
            print(f"    {n:5s} (C gone {tc:.1e}, Xo {xo:.2f}) " + " ".join(rs) + "  L1 " + " ".join(l1))


if __name__ == "__main__":
    main()
