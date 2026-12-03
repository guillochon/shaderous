"""Silicon burning as a path: the table of the hybrid burning scheme (prototype; the Kushnir feedback; docs/numerics.md, Hybrid step).

Once oxygen has burned, the reference network (burner.py) takes ash of any reasonable start along
nearly the same path toward its own equilibrium (nse.net_equilibrium) at a given density and
temperature: compositions from Si-rich ash and from burned C/O agree to L1 0.02-0.1 at the same
energy released. So at each (rho, T) one path, from burned C/O, describes silicon burning: the
progress p = (g - g0) / (g_eq - g0), with g the iron group's mass fraction (Ti44 to Ni56), and
along it the time t(p) and the composition X(p). (Not the energy released: above about 5e9 K the
helium that photodisintegration frees takes up nearly all the energy nickel releases, so q barely
moves along the path, and at low density it falls.) A step of dt moves a cell along t, which composes exactly at a
fixed temperature (two steps of dt are one of 2 dt), where the surrogate's single steps do not.

For each grid point: C/O 50/50 integrated at constant T; the path starts where X(C12) + X(O16)
falls below CO_END, and P progress points (evenly spaced to p = 0.5, then 1 - p log-spaced from 0.5 to 1e-4) record t and X.
Points whose oxygen does not burn within T_MAX seconds, or whose equilibrium holds less than
G_MIN more of the iron group than the path's start, are marked invalid.

    tools/burn/.venv/Scripts/python tools/burn/qse_table.py
Writes tools/burn/qsetable.npz.
"""
import time
from multiprocessing import Pool

import numpy as np

LOG_RHO = np.arange(6.0, 9.51, 0.25)
T9 = np.round(np.arange(3.0, 7.01, 0.1), 2)
P = 48
CO_END = 0.02
T_MAX = 1e3
FE = slice(9, 13)          # Ti44, Cr48, Fe52, Ni56: the iron group
G_MIN = 0.05               # a path must raise the iron group by at least this much
PS = np.concatenate([np.linspace(0, 0.5, 17)[:-1], 1.0 - np.logspace(np.log10(0.5), -4, P - 16)])  # 0..0.5 even, then to 0.9999


def one(args):
    import burner
    from scipy.integrate import solve_ivp
    from nse import _rhs_const_t, net_equilibrium, A
    lr, t9 = args
    rho, T = 10.0 ** lr, t9 * 1e9
    Xe = net_equilibrium(rho, T)
    ge = Xe[FE].sum()
    ts = np.concatenate([[0.0], np.logspace(-9, np.log10(T_MAX), 1500)])
    try:
        s = solve_ivp(_rhs_const_t, (0, T_MAX), burner.composition(c12=0.5, o16=0.5) / A, method="BDF",
                      args=(rho, T), rtol=1e-8, atol=1e-14, t_eval=ts)
    except Exception:  # noqa: BLE001
        return None
    X = (np.maximum(s.y, 0) * A[:, None]).T
    X /= X.sum(axis=1, keepdims=True)
    co = X[:, 1] + X[:, 2]
    k0 = int(np.argmax(co < CO_END))
    if co[k0] >= CO_END:
        return None
    gs = X[:, FE].sum(axis=1)
    g0 = gs[k0]
    if ge <= g0 + G_MIN:
        return None
    p = (gs[k0:] - g0) / (ge - g0)
    p = np.maximum.accumulate(np.clip(p, 0, 1))               # monotone along the path
    t = ts[k0:] - ts[k0]
    # sample at PS: the first time p reaches each level (past the end: the last time)
    idx = np.minimum(np.searchsorted(p, PS), len(p) - 1)
    return g0, ge, t[idx], X[k0:][idx], Xe


def main():
    jobs = [(lr, t9) for lr in LOG_RHO for t9 in T9]
    t0 = time.time()
    from gen_data import workers
    from dagger import init
    with Pool(workers(), initializer=init) as pool:
        out = pool.map(one, jobs, chunksize=2)
    nr, nt = len(LOG_RHO), len(T9)
    valid = np.array([o is not None for o in out]).reshape(nr, nt)
    g0 = np.array([o[0] if o else np.nan for o in out]).reshape(nr, nt)
    ge = np.array([o[1] if o else np.nan for o in out]).reshape(nr, nt)
    tp = np.stack([o[2] if o else np.full(P, np.nan) for o in out]).reshape(nr, nt, P)
    Xp = np.stack([o[3] if o else np.full((P, 13), np.nan) for o in out]).reshape(nr, nt, P, 13)
    Xe = np.stack([o[4] if o else np.full(13, np.nan) for o in out]).reshape(nr, nt, 13)
    np.savez_compressed("qsetable.npz", log_rho=LOG_RHO, T9=T9, p=PS, valid=valid, g0=g0, ge=ge, t=tp, X=Xp, Xeq=Xe)
    print(f"qsetable.npz: {valid.sum()} of {valid.size} points valid; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
