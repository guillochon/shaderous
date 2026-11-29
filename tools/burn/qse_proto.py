"""Prototype of the hybrid burning step (plans/kushnir-feedback.md): Townsley et al. 2016's three
stages as the reference network's own paths, which compose exactly across step sizes at a fixed
temperature, and the surrogate for every state the paths do not describe:
  stage 1, carbon burning (X_C >= C_OFF): X_C is the clock, and a cell follows the C/O path whose
           oxygen at its X_C matches its own (qse_stages_table.py);
  stage 2, oxygen burning (X_C < C_OFF, X_O >= O_OFF): X_O is the clock, and a cell takes the
           oxygen path's change of composition between its X_O and the X_O dt later;
  stage 3, silicon burning (C + O < CO_ON): the iron group is the clock (qse_table.py), below.
A step runs a cell through the stages in turn: when it reaches a stage's end before dt is up, the
temperature follows the energy released so far and the rest of dt goes to the next stage. Each
stage's change is taken at the mean of the temperatures before and after it (predictor-corrector).
Whatever time is left where no table applies goes to the surrogate. QSE_STAGES=0 leaves stages 1
and 2 to the surrogate (the hybrid as first built).

A stage-3 step of dt for a cell in the path's range (valid table point, C + O < CO_ON, p >= 0):
  1. g = the iron group's mass fraction; p = (g - g0) / (g_eq - g0) at the cell's (rho, T), bilinear
     in the table;
  2. the path's time at p, plus dt, back to a progress p'; the composition is the path's at p'
     (the cell is put on the path at its own iron-group fraction);
  3. the temperature follows the energy released (train.heat), and steps 1-2 are taken again at the
     mean of the old and new temperatures.
Other cells take the surrogate's step.

    tools/burn/.venv/Scripts/python tools/burn/qse_proto.py model.pt     (Kushnir's cases and stepscore's starts)
"""
import os
import sys

import numpy as np
import torch

import train

TAB = dict(np.load(train.HERE / "qsetable.npz"))   # decompressed once: an NpzFile reads on every access
LR, T9G, PS = TAB["log_rho"], TAB["T9"], TAB["p"]
FE = slice(9, 13)          # the iron group, the path's progress variable (qse_table.py)
CO_ON = 0.03               # carbon + oxygen below this: on the path (the table's paths start at 0.02)

ST = dict(np.load(train.HERE / "qsestages.npz"))        # stages 1 and 2 (qse_stages_table.py)
STAGES = os.environ.get("QSE_STAGES", "1") != "0"
C_OFF = float(ST["c_off"])  # carbon below this: stage 2
O_OFF = 0.02               # oxygen below this: stage 3 (the silicon path starts at C + O < 0.02)
HE_MAX = 0.01              # more helium than this: the surrogate (the paths hold none)
O_SLACK = 0.06             # stage 1: a cell may hold this much more oxygen than its nearest path


def _corners(lr, t9):
    """Bilinear weights and indices into the table, and whether all four corners are valid."""
    fi = np.clip((lr - LR[0]) / (LR[1] - LR[0]), 0, len(LR) - 1.000001)
    fj = np.clip((t9 - T9G[0]) / (T9G[1] - T9G[0]), 0, len(T9G) - 1.000001)
    i, j = fi.astype(int), fj.astype(int)
    u, v = fi - i, fj - j
    ok = TAB["valid"][i, j] & TAB["valid"][i + 1, j] & TAB["valid"][i, j + 1] & TAB["valid"][i + 1, j + 1]
    inside = (lr >= LR[0]) & (lr <= LR[-1]) & (t9 >= T9G[0]) & (t9 <= T9G[-1])
    w = [((1 - u) * (1 - v), i, j), (u * (1 - v), i + 1, j), ((1 - u) * v, i, j + 1), (u * v, i + 1, j + 1)]
    return w, ok & inside


def _lerp(name, w):
    a = TAB[name]
    return sum(c.reshape(c.shape + (1,) * (a.ndim - 2)) * np.nan_to_num(a[i, j]) for c, i, j in w)


def path_step(lr, T, X, dt):
    """For each row: (on_path, X') with X' the composition after dt along the path at temperature T."""
    w, ok = _corners(lr, T / 1e9)
    g0, ge = _lerp("g0", w), _lerp("ge", w)
    tp, Xp = _lerp("t", w), _lerp("X", w)                 # (n, P), (n, P, 13)
    g = X[:, FE].sum(axis=1)
    p = (g - g0) / np.where(ge > g0, ge - g0, np.inf)
    on = ok & (p >= 0) & (ge > g0) & (X[:, 1] + X[:, 2] < CO_ON)
    Xn = X.copy()
    k = np.nonzero(on)[0]
    if len(k) == 0:
        return on, Xn
    rows = np.arange(len(k))
    # each row's progress at its own nodes, from the stored compositions (the table samples the
    # first time past each nominal level, so a node's progress sits a little past PS; using PS would
    # gain that offset on every projection and compound over small steps)
    pg = np.maximum.accumulate((Xp[k][..., FE].sum(axis=-1) - g0[k, None]) / (ge[k] - g0[k])[:, None], axis=1)
    # log(t + t1), t1 the path's time at the first node past 0: linear in t near the path's start
    # (where log t would run off to -inf), logarithmic later
    t1 = np.maximum(tp[k, 1], 1e-12)[:, None]
    lt = np.maximum.accumulate(np.log(tp[k] + t1), axis=1)       # (m, P), nondecreasing

    def locate(grid, v):
        """Row-wise node index and fraction of v on a nondecreasing grid (clamped to the ends)."""
        i = np.clip((grid < v[:, None]).sum(axis=1) - 1, 0, grid.shape[1] - 2)
        span = grid[rows, i + 1] - grid[rows, i]
        f = np.clip((v - grid[rows, i]) / np.where(span > 0, span, 1.0), 0, 1)
        return i, np.where(span > 0, f, 1.0)

    i, f = locate(pg, p[k])                                    # where the cell is on the path
    l_star = lt[rows, i] + f * (lt[rows, i + 1] - lt[rows, i])
    dk = np.broadcast_to(np.asarray(dt, dtype=np.float64), (len(X),))[k]   # dt: one, or per row
    j, g = locate(lt, np.log(np.exp(l_star) + dk))             # where it is dt later
    Xk = Xp[k, j] + g[:, None] * (Xp[k, j + 1] - Xp[k, j])
    Xn[k] = np.maximum(Xk, 0)
    return on, Xn


def heat_np(X0, X1, rho, T):
    D = torch.tensor(X1 - X0, dtype=torch.float64, device=train.dev)
    with torch.no_grad():
        return train.heat(D.float(), torch.tensor(X1, dtype=torch.float32, device=train.dev),
                          torch.tensor(rho, dtype=torch.float32, device=train.dev),
                          torch.tensor(T, dtype=torch.float32, device=train.dev)).double().cpu().numpy()


def _st_lerp(name, lr, t9, log=False):
    """A stage table bilinear in (log rho, T9) per row, NaN where a corner is or outside the grid
    (times in log: they change by orders of magnitude across a T9 cell)."""
    LRs, Ts = ST["log_rho"], ST["T9"]
    fi = (lr - LRs[0]) / (LRs[1] - LRs[0])
    fj = (t9 - Ts[0]) / (Ts[1] - Ts[0])
    inside = (fi >= 0) & (fi <= len(LRs) - 1) & (fj >= 0) & (fj <= len(Ts) - 1)
    fi = np.clip(fi, 0, len(LRs) - 1.000001)
    fj = np.clip(fj, 0, len(Ts) - 1.000001)
    i, j = fi.astype(int), fj.astype(int)
    u, v = fi - i, fj - j
    a = ST[name]
    if log:
        a = np.log(np.maximum(a, 1e-30))
    sh = (-1,) + (1,) * (a.ndim - 2)
    out = (((1 - u) * (1 - v)).reshape(sh) * a[i, j] + (u * (1 - v)).reshape(sh) * a[i + 1, j]
           + ((1 - u) * v).reshape(sh) * a[i, j + 1] + (u * v).reshape(sh) * a[i + 1, j + 1])
    out[~inside] = np.nan
    return np.exp(out) if log else out


def _along(lv, tl, Xl, x, dt, end):
    """A step of dt along per-row paths on common decreasing clock levels lv (carbon or oxygen),
    with times tl (m, L) and compositions Xl (m, L, 13), NaN where a path has no value. The cell's
    clock is x; the stage ends at level index `end`. Returns (ok, the change of composition, the
    time left over past the stage's end)."""
    rows = np.arange(len(x))
    llv = np.log(lv)
    i = np.clip((lv >= x[:, None]).sum(axis=1) - 1, 0, len(lv) - 2)    # lv[i] >= x > lv[i + 1]
    f = np.clip((llv[i] - np.log(np.maximum(x, 1e-30))) / (llv[i] - llv[i + 1]), 0, 1)
    ok = (i < end) & (x <= lv[0]) & np.isfinite(tl[rows, i]) & np.isfinite(tl[:, end])
    ok &= np.isfinite(Xl[rows, i]).all(axis=1) & np.isfinite(Xl[:, end]).all(axis=1)
    tz = np.maximum.accumulate(np.where(np.isfinite(tl), tl, 0.0)[:, :end + 1], axis=1)
    Xz = np.nan_to_num(Xl)
    tc = tz[rows, i] + f * (tz[rows, i + 1] - tz[rows, i])
    Xc = Xz[rows, i] + f[:, None] * (Xz[rows, i + 1] - Xz[rows, i])
    tn = tc + dt
    left = np.maximum(tn - tz[:, end], 0.0)
    j = np.clip((tz <= tn[:, None]).sum(axis=1) - 1, 0, end - 1)
    span = tz[rows, j + 1] - tz[rows, j]
    g = np.clip((tn - tz[rows, j]) / np.where(span > 0, span, 1.0), 0, 1)
    Xn = Xz[rows, j] + g[:, None] * (Xz[rows, j + 1] - Xz[rows, j])
    Xn = np.where((left > 0)[:, None], Xz[:, end], Xn)
    return ok, Xn - Xc, left


def _apply(X, D):
    """X plus a path's change, kept nonnegative and normalized (a cell short of a species the path
    burns loses only what it has)."""
    Xn = np.maximum(X + D, 0.0)
    return Xn / Xn.sum(axis=1, keepdims=True)


def stage_step(lr, T, X, dt):
    """Stages 1 and 2 at temperature T for each row: (on, X', time left over at the stage's end)."""
    n = len(X)
    on, Xn, left = np.zeros(n, bool), X.copy(), np.zeros(n)
    t9 = T / 1e9
    base = X[:, 0] <= HE_MAX
    c1 = np.nonzero(base & (X[:, 1] >= C_OFF))[0]                 # stage 1: carbon
    if len(c1):
        lv = ST["xcl"]
        end = int(np.argmax(lv <= C_OFF))
        tl = _st_lerp("tc", lr[c1], t9[c1], log=True)            # (m, C, L)
        Xl = _st_lerp("Xc", lr[c1], t9[c1])                      # (m, C, L, 13)
        x, o = X[c1, 1], X[c1, 2]
        rows = np.arange(len(c1))
        llv = np.log(lv)
        i = np.clip((lv >= x[:, None]).sum(axis=1) - 1, 0, len(lv) - 2)
        f = np.clip((llv[i] - np.log(x)) / (llv[i] - llv[i + 1]), 0, 1)
        oc = Xl[rows, :, i, 2] + f[:, None] * (Xl[rows, :, i + 1, 2] - Xl[rows, :, i, 2])  # (m, C)
        # the two paths whose oxygen at the cell's carbon brackets the cell's (more start carbon,
        # less oxygen). A path that never held this much carbon (the first few) has no value: it
        # counts as +inf, and a cell with more oxygen than every path that reaches its carbon
        # takes the nearest one when within O_SLACK (the starts are 0.05 apart in carbon)
        oc = np.where(np.isfinite(oc), oc, np.inf)
        k = np.clip((oc >= o[:, None]).sum(axis=1) - 1, 0, oc.shape[1] - 2)
        oa, ob = oc[rows, k], oc[rows, k + 1]
        top = ~np.isfinite(oa) & np.isfinite(ob) & (o - ob <= O_SLACK)
        good = (np.isfinite(oa) & np.isfinite(ob) & (oa >= o) & (o >= ob) & (oa > ob)) | top
        with np.errstate(invalid="ignore"):
            w = np.nan_to_num(np.clip((oa - o) / np.where(oa > ob, oa - ob, 1.0), 0, 1))
        w = np.where(top, 1.0, w)
        with np.errstate(invalid="ignore"):          # path k is NaN where top: w = 1 takes k + 1
            tl2 = np.where(top[:, None], tl[rows, k + 1],
                           (1 - w)[:, None] * tl[rows, k] + w[:, None] * tl[rows, k + 1])
            Xl2 = np.where(top[:, None, None], Xl[rows, k + 1],
                           (1 - w)[:, None, None] * Xl[rows, k] + w[:, None, None] * Xl[rows, k + 1])
        ok, D, lf = _along(lv, tl2, Xl2, x, dt[c1], end)
        ok &= good
        r = c1[ok]
        on[r], Xn[r], left[r] = True, _apply(X[r], D[ok]), lf[ok]
    c2 = np.nonzero(base & (X[:, 1] < C_OFF) & (X[:, 2] >= O_OFF))[0]   # stage 2: oxygen
    if len(c2):
        lv = ST["xol"]
        end = int(np.argmax(lv <= O_OFF))
        tl = _st_lerp("to", lr[c2], t9[c2], log=True)
        Xl = _st_lerp("Xo", lr[c2], t9[c2])
        ok, D, lf = _along(lv, tl, Xl, X[c2, 2], dt[c2], end)
        r = c2[ok]
        on[r], Xn[r], left[r] = True, _apply(X[r], D[ok]), lf[ok]
    return on, Xn, left


def _si_step(lr, T, X, dt):
    on, Xn = path_step(lr, T, X, dt)
    return on, Xn, np.zeros(len(X))


def covered(rho, T, X, chunk=2000):
    """Which states a table steps (any stage): the surrogate is trained on the rest."""
    lr = np.log10(np.asarray(rho, dtype=np.float64))
    T, X = np.asarray(T, dtype=np.float64), np.asarray(X, dtype=np.float64)
    out = np.zeros(len(X), bool)
    stages = ([stage_step] if STAGES else []) + [_si_step]
    for a in range(0, len(X), chunk):
        s = slice(a, a + chunk)
        dt = np.full(len(X[s]), 1e-12)
        for st in stages:
            out[s] |= st(lr[s], T[s], X[s], dt)[0]
    return out


def _pc(step, lr, X, T, dt, rho):
    """A table step at the mean of the temperatures before and after it."""
    on, Xa, _ = step(lr, T, X, dt)
    Ta = heat_np(X, Xa, rho, T)
    on2, Xb, left = step(lr, 0.5 * (T + Ta), X, dt)
    return on & on2, Xb, left


def hybrid_roll(model, rho, X0, T0, dt, steps):
    rho = np.asarray(rho, dtype=np.float64)
    lr = np.log10(rho)
    X, T = np.array(X0, dtype=np.float64), np.array(T0, dtype=np.float64)
    n = len(X)
    r_t = torch.tensor(lr, dtype=torch.float32, device=train.dev)
    rho_t = torch.tensor(rho, dtype=torch.float32, device=train.dev)
    stages = ([stage_step] if STAGES else []) + [_si_step]
    for _ in range(steps):
        rem = np.full(n, float(dt))
        for _pass in range(3):        # carbon -> oxygen -> silicon can all happen in one step
            moved = np.zeros(n, bool)
            for st in stages:
                k = np.nonzero((rem > 0) & ~moved)[0]
                if len(k) == 0:
                    continue
                on, Xb, left = _pc(st, lr[k], X[k], T[k], rem[k], rho[k])
                if not on.any():
                    continue
                kk = k[on]
                T[kk] = heat_np(X[kk], Xb[on], rho[kk], T[kk])
                X[kk], rem[kk] = Xb[on], left[on]
                moved[kk] = True
            if not moved.any():
                break
        o = np.nonzero(rem > 0)[0]      # where no table applies: the surrogate, for the time left
        if len(o):
            Xt = torch.tensor(X[o], dtype=torch.float32, device=train.dev)
            Tt = torch.tensor(T[o], dtype=torch.float32, device=train.dev)
            ld = torch.tensor(np.log10(rem[o]), dtype=torch.float32, device=train.dev)
            with torch.no_grad():
                D = model(r_t[o], torch.log10(Tt), ld, Xt)
                X1 = (Xt + D).clamp_min(0.0)
                T1 = train.heat(D, X1, rho_t[o], Tt)
            X[o], T[o] = X1.double().cpu().numpy(), T1.double().cpu().numpy()
    return X, T


def main():
    import burner
    from score import Half
    m = train.load_model(sys.argv[1] if len(sys.argv) > 1 else "model_dagger_36a.pt")
    m.net = Half(m.net)
    X0 = np.zeros(13)
    X0[1] = X0[2] = 0.5
    for rho, T0, tend, dts in [(1e7, 3.5e9, 0.1, (3e-6, 1e-5, 3e-5, 1e-4, 1e-3)), (2.1e7, 4.4e9, 1.2e-4, (3e-6, 1e-5, 3e-5, 1.2e-4))]:
        Xr, Tr, _ = burner.burn(X0, rho, T0, tend)
        row = []
        for dt in dts:
            X, T = hybrid_roll(m, [rho], X0[None], [T0], dt, int(round(tend / dt)))
            row.append(f"{dt:.0e}: {X[0, 12]:.2f}")
        print(f"rho={rho:.1e} T0={T0:.1e} to {tend:g} s: reference Ni56 {Xr[12]:.2f};  hybrid Ni56 " + "  ".join(row), flush=True)


if __name__ == "__main__":
    main()
