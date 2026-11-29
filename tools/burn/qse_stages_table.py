"""Carbon and oxygen burning as paths: the stage-1 and stage-2 tables of the hybrid burning step
(Townsley et al. 2016's first two stages; plans/kushnir-feedback.md; silicon burning, the third,
is qse_table.py).

What the reference network does at a fixed (rho, T) (qse_stages_check.py, qse_deltas_check.py):
  carbon:  -dX_C/dt is a function of X_C alone for every start (within 3-5%), so X_C is a clock;
           what carbon burns into depends on the start's O/C ratio, so one path per start
           C/O ratio (C0S), and a cell follows the path whose oxygen at its own X_C matches its
           own (interpolated between the two that bracket it);
  oxygen:  once carbon is gone, -dX_O/dt is a function of X_O alone (within 3%), and the change of
           composition per unit of oxygen burned is the same for every start (L1 0.001-0.03 below
           X_O 0.15), the iron group a spectator; so one path, from the most oxygen-rich C/O start,
           and a cell takes that path's change between its X_O and the X_O dt later.

For each grid point and each start C/O ratio: integrated at constant T until X_O falls below
O_END (or T_MAX). Stored for stage 1 at carbon levels XCL: the time and composition when X_C first
falls below each (NaN above the start's carbon or where carbon never gets there; the start's own carbon is a level); for stage 2,
from the C0S[0] start (most oxygen) after X_C < C_OFF: time and composition at oxygen levels XOL.

    tools/burn/.venv/Scripts/python tools/burn/qse_stages_table.py          (writes qsestages.npz)
    tools/burn/.venv/Scripts/python tools/burn/qse_stages_table.py time     (times one grid point)
On Unity: sbatch --export=ALL,SCRIPT=qse_stages_table.py tools/burn/unity/cpu.sbatch
"""
import sys
import time
from multiprocessing import Pool

import numpy as np

LOG_RHO = np.arange(5.0, 10.01, 0.5)
T9 = np.round(np.arange(1.5, 7.01, 0.1), 2)
C0S = np.round(np.arange(0.1, 0.91, 0.05), 2)            # start carbon; the rest oxygen
# stage-1 carbon levels: log-spaced, plus each start's own carbon (a fresh cell sits on its path's first level)
XCL = np.unique(np.concatenate([np.logspace(np.log10(0.9), np.log10(0.005), 48), C0S]))[::-1]
XOL = np.logspace(np.log10(0.8), np.log10(0.01), 48)    # stage-2 oxygen levels
C_OFF = 0.01               # carbon below this: stage 2
O_END = 0.008              # integrate until oxygen is below this
T_MAX = 1e3


def levels(x, t, X, lv):
    """Time and composition when x first falls below each level, interpolated between samples in
    log x (NaN where it never does or starts below)."""
    tl = np.full(len(lv), np.nan)
    Xl = np.full((len(lv), X.shape[1]), np.nan)
    for i, v in enumerate(lv):
        if abs(v - x[0]) < 1e-9:          # the start itself
            tl[i], Xl[i] = t[0], X[0]
            continue
        k = int(np.argmax(x < v))
        if x[k] >= v or k == 0 or x[0] < v:
            continue
        a, b = np.log(max(x[k - 1], 1e-30)), np.log(max(x[k], 1e-30))
        f = (np.log(v) - a) / (b - a) if b < a else 1.0
        tl[i] = t[k - 1] + f * (t[k] - t[k - 1])
        Xl[i] = X[k - 1] + f * (X[k] - X[k - 1])
    return tl, Xl


def one(args):
    import burner
    from scipy.integrate import solve_ivp
    from nse import _rhs_const_t, A
    lr, t9, c0 = args
    rho, T = 10.0 ** lr, t9 * 1e9
    X0 = burner.composition(c12=c0, o16=1.0 - c0)

    def o_done(t, y, *a):
        return y[2] * A[2] - O_END
    o_done.terminal = True
    ts = np.concatenate([[0.0], np.logspace(-12, np.log10(T_MAX), 3000)])
    try:
        s = solve_ivp(_rhs_const_t, (0, T_MAX), X0 / A, method="BDF", args=(rho, T), rtol=1e-8,
                      atol=1e-14, t_eval=ts, events=o_done)
    except Exception:  # noqa: BLE001
        return None
    t = s.t
    X = (np.maximum(s.y, 0) * A[:, None]).T
    X /= X.sum(axis=1, keepdims=True)
    tc, Xc = levels(X[:, 1], t, X, XCL)
    to = Xo = None
    done = X[:, 1] < C_OFF
    if done.any():
        k0 = int(np.argmax(done))
        to, Xo = levels(X[k0:, 2], t[k0:], X[k0:], XOL)
    return tc, Xc, to, Xo


def main():
    from dagger import init
    from gen_data import workers
    if sys.argv[1:] == ["time"]:
        init()
        for t9 in (2.0, 3.5, 6.0):
            t0 = time.time()
            r = one((8.0, t9, 0.5))
            print(f"T9 {t9}: {time.time() - t0:.1f} s, carbon levels {np.isfinite(r[0]).sum()}, "
                  f"oxygen levels {0 if r[2] is None else np.isfinite(r[2]).sum()}", flush=True)
        return
    jobs = [(lr, t9, c0) for lr in LOG_RHO for t9 in T9 for c0 in C0S]
    t0 = time.time()
    with Pool(workers(), initializer=init) as pool:
        out = pool.map(one, jobs, chunksize=1)
    nr, nt, nc, L = len(LOG_RHO), len(T9), len(C0S), len(XCL)
    tc = np.full((nr, nt, nc, L), np.nan)
    Xc = np.full((nr, nt, nc, L, 13), np.nan)
    to = np.full((nr, nt, len(XOL)), np.nan)
    Xo = np.full((nr, nt, len(XOL), 13), np.nan)
    for n, o in enumerate(out):
        if o is None:
            continue
        i, rest = divmod(n, nt * nc)
        j, c = divmod(rest, nc)
        tc[i, j, c], Xc[i, j, c] = o[0], o[1]
        if c == 0 and o[2] is not None:
            to[i, j], Xo[i, j] = o[2], o[3]
    np.savez_compressed("qsestages.npz", log_rho=LOG_RHO, T9=T9, c0=C0S, xcl=XCL, xol=XOL,
                        tc=tc, Xc=Xc, to=to, Xo=Xo, c_off=C_OFF)
    print(f"qsestages.npz: {sum(o is not None for o in out)} of {len(out)} burns; "
          f"oxygen paths {np.isfinite(to).any(axis=-1).sum()} of {nr * nt}; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
