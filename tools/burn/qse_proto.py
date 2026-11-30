"""Prototype of the hybrid burning step (plans/kushnir-feedback.md): Townsley et al. 2016's three
stages as the reference network's own paths, which compose exactly across step sizes at a fixed
temperature, and the surrogate for every state the paths do not describe:
  stage 1, carbon burning (X_C >= C_OFF): X_C is the clock, and a cell follows the C/O path whose
           oxygen at its X_C matches its own (qse_stages_table.py);
  stage 2, oxygen burning (X_C < C_OFF, X_O >= O_OFF): X_O is the clock, and a cell takes the
           oxygen path's change of composition between its X_O and the X_O dt later;
  stage 3, silicon burning (C + O < CO_ON): the iron group is the clock (qse_table.py), below.
Stages 1 and 2 follow self-heated paths (constant density, as in Shaderous), on which a burn is
autonomous: a cell is put on the path through its own temperature and clock, and stays on it over
any step. A step runs a cell through the stages in turn: when it reaches a stage's end before dt
is up, the temperature follows the energy released so far (train.heat) and the rest of dt goes to
the next stage. The silicon path is at constant temperature, taken at the mean of the
temperatures before and after its step (predictor-corrector).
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
HE_SLACK_SI = 0.05         # and helium within this of the path's

ST = dict(np.load(train.HERE / "qsestages.npz"))        # stages 1 and 2 (qse_stages_table.py)
STAGES = os.environ.get("QSE_STAGES", "1") != "0"
SI_TABLE = os.environ.get("QSE_SI", "1") != "0"   # 0: no constant-temperature silicon table
STAGE3 = os.environ.get("QSE_STAGE3", "0") == "1"   # 1: the self-heated silicon stage (experimental: 2 of 3 worst step-test starts improve, it overshoots Ni56; off by default)
C_OFF = float(ST["c_off"])  # carbon below this: stage 2
O_OFF = 0.02               # oxygen below this: stage 3 (the silicon path starts at C + O < 0.02)
HE_MAX = 0.01              # stage 1: more helium than this goes to the surrogate (fresh fuel holds none)
HE_MAX2 = 0.1              # stage 2: the paths' own photodisintegration helium is allowed
T9_ON1 = 2.0               # stage 1 only from this temperature: ignition itself is the surrogate's
BIG_STEP = 0.5             # stages 1-2 take a step only if it burns at least this share of the fuel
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
    # The path is burned C/O: a cell whose helium differs from the path's where it sits is not on
    # it (helium-rich fuel passes C + O < CO_ON, and the table put pure helium at 2.6e6 g/cc on a
    # C/O path: L1 1.7 at 3 ms against the surrogate's 0.02-0.16, 2026-11-30)
    he_path = Xp[k, i, 0] + f * (Xp[k, i + 1, 0] - Xp[k, i, 0])
    near = np.abs(X[k, 0] - he_path) <= HE_SLACK_SI
    on[k[~near]] = False
    Xn[k[near]] = np.maximum(Xk[near], 0)
    return on, Xn


def heat_np(X0, X1, rho, T):
    D = torch.tensor(X1 - X0, dtype=torch.float64, device=train.dev)
    with torch.no_grad():
        return train.heat(D.float(), torch.tensor(X1, dtype=torch.float32, device=train.dev),
                          torch.tensor(rho, dtype=torch.float32, device=train.dev),
                          torch.tensor(T, dtype=torch.float32, device=train.dev)).double().cpu().numpy()


def _fill_stage2_starts():
    """Each oxygen path's record begins where carbon is gone, below the first oxygen level, so a
    cell that has just left carbon burning (on that same path) sits above the first recorded
    level and finds no node to interpolate from. The level just above the first recorded one is
    filled with the same path's state when its oxygen passed that level, read from the carbon
    stage's record (the path's oxygen falls while its carbon burns), interpolated in log X_O
    between the two carbon-stage nodes that bracket it. (Carrying the path back from its start
    by extrapolation instead was unreliable: half the paths needed factors above 1, some
    above 60.)"""
    to, Xo, To = ST["to"], ST["Xo"], ST["To"]
    if to.ndim != 4:
        return
    lvo = ST["xol"]
    fin = np.isfinite(to)
    first = np.argmax(fin, axis=-1)                        # first recorded oxygen level
    has = fin.any(axis=-1) & (first > 0)
    idx = np.nonzero(has)
    j = first[idx] - 1
    v = lvo[j]                                             # the level to fill
    Oc = ST["Xc"][idx][..., 2]                             # (k, L): the path's oxygen at each carbon node
    Oc = np.where(np.isfinite(ST["tc"][idx]), Oc, np.nan)
    below = np.isfinite(Oc) & (Oc < v[:, None])
    n = np.argmax(below, axis=1)                           # first carbon node with oxygen below the level
    rows = np.arange(len(n))
    ok = below.any(axis=1) & (n > 0)
    n = np.maximum(n, 1)
    oa, ob = Oc[rows, n - 1], Oc[rows, n]
    ok &= np.isfinite(oa) & (oa >= v)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.clip((np.log(oa) - np.log(v)) / (np.log(oa) - np.log(ob)), 0, 1)
    g = np.where(ok, g, 0.0)
    tcr, Xcr, Tcr = ST["tc"][idx], ST["Xc"][idx], ST["Tc"][idx]
    to[idx + (j,)] = np.where(ok, tcr[rows, n - 1] + g * (tcr[rows, n] - tcr[rows, n - 1]), np.nan)
    Xo[idx + (j,)] = np.where(ok[:, None], Xcr[rows, n - 1] + g[:, None] * (Xcr[rows, n] - Xcr[rows, n - 1]), np.nan)
    To[idx + (j,)] = np.where(ok, Tcr[rows, n - 1] + g * (Tcr[rows, n] - Tcr[rows, n - 1]), np.nan)
    ST["filled"] = int(ok.sum())


_fill_stage2_starts()


def _rho_corners(lr):
    """The two density rows of the stage tables around each row's density, its weight toward the
    upper one, and whether it is inside the grid."""
    LRs = ST["log_rho"]
    fi = (lr - LRs[0]) / (LRs[1] - LRs[0])
    inside = (fi >= 0) & (fi <= len(LRs) - 1)
    fi = np.clip(fi, 0, len(LRs) - 1.000001)
    i = fi.astype(int)
    return i, fi - i, inside


def _level(lv, x):
    """Level index i (lv[i] >= x > lv[i + 1]) and fraction f in log x on decreasing levels."""
    llv = np.log(lv)
    i = np.clip((lv >= x[:, None]).sum(axis=1) - 1, 0, len(lv) - 2)
    f = np.clip((llv[i] - np.log(np.maximum(x, 1e-30))) / (llv[i] - llv[i + 1]), 0, 1)
    return i, f


def _bracket(vals, v):
    """Along the last axis of vals (increasing where it has values): the first index k with
    vals[k] <= v <= vals[k + 1], both values present, the weight toward k + 1, and whether one
    exists. NaN gaps can sit at either end: cold starts never reach a level, and at high density
    hot starts burn oxygen below a level while carbon still burns, before the oxygen record
    begins (so a count of values below v, which assumed gaps only at the cold end, failed)."""
    a, b = vals[..., :-1], vals[..., 1:]
    vv = v[..., None]
    with np.errstate(invalid="ignore"):
        br = np.isfinite(a) & np.isfinite(b) & (a <= vv) & (vv <= b) & (b > a)
    ok = br.any(axis=-1)
    k = np.argmax(br, axis=-1)
    lo = np.take_along_axis(vals, k[..., None], -1)[..., 0]
    hi = np.take_along_axis(vals, k[..., None] + 1, -1)[..., 0]
    with np.errstate(invalid="ignore"):
        w = np.nan_to_num(np.clip((v - lo) / np.where(hi > lo, hi - lo, 1.0), 0, 1))
    return k, w, ok


def _follow(i, f, tp, Xp, W, dt, end):
    """A step of dt along a blend of self-heated paths. tp (m, P, L) and Xp (m, P, L, 13): each
    row's P paths at the clock levels, W (m, P) their weights; the cell sits at level i + f. Each
    path's time is taken from the cell's place on it and blended in log (times to go differ by
    orders of magnitude between neighbouring start temperatures). Returns (ok, the change of
    composition, the time left over past level `end`)."""
    m, P, L = tp.shape
    rows = np.arange(m)
    ti = tp[rows, :, i]
    tcur = ti + f[:, None] * (tp[rows, :, i + 1] - ti)                      # (m, P)
    Xi = Xp[rows, :, i]
    Xcur = Xi + f[:, None, None] * (Xp[rows, :, i + 1] - Xi)                # (m, P, 13)
    lvl = np.arange(L)
    fut = (lvl[None, :] > i[:, None]) & (lvl[None, :] <= end)                # (m, L)
    used = W > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        tau = tp - tcur[:, :, None]
        lt = np.log(np.maximum(tau, 1e-30))
    fin = np.isfinite(lt) & np.isfinite(Xp).all(axis=-1)
    ok = (i < end) & (np.isfinite(tcur) | ~used).all(axis=1)
    ok &= (fin | ~used[:, :, None] | ~fut[:, None, :]).all(axis=(1, 2))
    Wz = W[:, :, None]
    tauB = np.exp((Wz * np.nan_to_num(lt)).sum(axis=1))                     # (m, L)
    XB = (Wz[..., None] * np.nan_to_num(Xp)).sum(axis=1)                    # (m, L, 13)
    XcB = (W[..., None] * np.nan_to_num(Xcur)).sum(axis=1)                  # (m, 13)
    tz = np.where(fut, tauB, 0.0)
    tz[:, end + 1:] = np.inf
    tz = np.maximum.accumulate(tz, axis=1)
    XZ = np.where(fut[..., None], XB, XcB[:, None, :])
    left = np.maximum(dt - tz[:, end], 0.0)
    j = np.clip((tz <= dt[:, None]).sum(axis=1) - 1, 0, end - 1)
    span = tz[rows, j + 1] - tz[rows, j]
    g = np.clip((dt - tz[rows, j]) / np.where(span > 0, span, 1.0), 0, 1)
    Xn = XZ[rows, j] + g[:, None] * (XZ[rows, j + 1] - XZ[rows, j])
    Xn = np.where((left > 0)[:, None], XZ[:, end], Xn)
    return ok, Xn - XcB, left


def _rows_fallback(weights, cok, ok):
    """The blend's weights, with a density row that finds no match dropped and the other taking
    its share: a cell between two rows was vetoed by the farther one (10% of the weight) having
    no path through its temperature (2026-11-29). Weights renormalized to sum to 1."""
    W = np.stack(weights, axis=1)
    h = W.shape[1] // 2                 # the first half of the paths are the lower row's
    a, b = cok
    W[:, :h] *= a[:, None]
    W[:, h:] *= b[:, None]
    tot = W.sum(axis=1)
    ok = ok & (a | b) & (tot > 0)
    return W / np.where(tot > 0, tot, 1.0)[:, None], ok


def _stage1(lr, T, X, dt):
    """Carbon burning: per density row, the start temperature whose path passes through the
    cell's temperature at its carbon (for each start C/O), then the two starts whose oxygen there
    brackets the cell's; eight paths in all, blended."""
    lv = ST["xcl"]
    end = int(np.argmax(lv <= C_OFF))
    x, o = X[:, 1], X[:, 2]
    m = len(X)
    rows = np.arange(m)
    i, f = _level(lv, x)
    ir, u, inside = _rho_corners(lr)
    NT, NC = ST["Tc"].shape[1], ST["Tc"].shape[2]
    jt, jc = np.arange(NT)[None, :, None], np.arange(NC)[None, None, :]
    paths, weights, ok, cok = [], [], inside.copy(), []
    for r, wr in ((ir, 1 - u), (ir + 1, u)):
        rr = r[:, None, None]
        Ti = ST["Tc"][rr, jt, jc, i[:, None, None]]
        Tx = Ti + f[:, None, None] * (ST["Tc"][rr, jt, jc, i[:, None, None] + 1] - Ti)   # (m, NT, NC)
        Oi = ST["Xc"][rr, jt, jc, i[:, None, None], 2]
        Ox = Oi + f[:, None, None] * (ST["Xc"][rr, jt, jc, i[:, None, None] + 1, 2] - Oi)
        kT, vT, okT = _bracket(np.moveaxis(Tx, 1, 2), np.repeat(T[:, None], NC, 1))     # (m, NC)
        Oa = np.take_along_axis(np.moveaxis(Ox, 1, 2), kT[..., None], -1)[..., 0]
        Ob = np.take_along_axis(np.moveaxis(Ox, 1, 2), kT[..., None] + 1, -1)[..., 0]
        oc = np.where(okT, (1 - vT) * Oa + vT * Ob, np.nan)                            # (m, NC)
        # the two starts whose oxygen at the cell's carbon and temperature brackets the cell's
        # (more start carbon, less oxygen; a start without a value counts as +inf, and a cell with
        # more oxygen than every start that has one takes the nearest within O_SLACK)
        # (only starts with less carbon than the cell count as +inf; one that fails the
        # temperature match at the other end, -inf)
        a = np.where(np.isfinite(oc), oc, np.where(ST["c0"][None, :] < x[:, None], np.inf, -np.inf))
        k = np.clip((a >= o[:, None]).sum(axis=1) - 1, 0, NC - 2)
        oa, ob = a[rows, k], a[rows, k + 1]
        top = ~np.isfinite(oa) & np.isfinite(ob) & (o - ob <= O_SLACK)
        good = (np.isfinite(oa) & np.isfinite(ob) & (oa >= o) & (o >= ob) & (oa > ob)) | top
        with np.errstate(invalid="ignore"):
            w = np.nan_to_num(np.clip((oa - o) / np.where(oa > ob, oa - ob, 1.0), 0, 1))
        w = np.where(top, 1.0, w)
        rok = good.copy()                 # this density row's own match
        cok.append(rok)
        for c, wc in ((k, 1 - w), (k + 1, w)):
            kt, vt = kT[rows, c], vT[rows, c]
            for t_, wt in ((kt, 1 - vt), (kt + 1, vt)):
                paths.append((r, t_, c))
                weights.append(wr * wc * wt)
    tp = np.stack([ST["tc"][r, t_, c] for r, t_, c in paths], axis=1)           # (m, 8, L)
    Xp = np.stack([ST["Xc"][r, t_, c] for r, t_, c in paths], axis=1)           # (m, 8, L, 13)
    W, ok = _rows_fallback(weights, cok, ok)
    okf, D, left = _follow(i, f, tp, Xp, W, dt, end)
    _carry_on(paths, W, tp[:, :, end], Xp[:, :, end], D, left)
    # only steps that burn through most of the stage: shorter ones are the surrogate's, which
    # does them better (the table's advantage is long steps, where the surrogate fails)
    ok &= -D[:, 1] >= BIG_STEP * x
    return ok & okf, D, left


def _carry_on(paths, W, t_end, X_end, D, left):
    """A cell that finishes carbon burning within the step keeps to the same paths, by time:
    each path's states past its own carbon end (Xpc, at times TAU after it, from the same burn)
    are followed for the time left, and the blend's change is added to D (left set to 0 where
    every weighted path covers it). Re-matching such a cell among the oxygen paths instead could
    pick the wrong start (several cross its temperature), and the oxygen record cannot serve:
    a path's oxygen can rise after carbon's end (neon burning into it) before it falls.
    t_end and X_end are kept for the call's shape. Modifies D and left in place."""
    over = np.nonzero(left > 0)[0]
    if len(over) == 0 or "Xpc" not in ST:
        return
    tau = ST["tau"]
    lt = np.log(np.maximum(tau, 1e-30))
    lf = left[over]
    q = np.clip(np.searchsorted(tau, lf) - 1, 0, len(tau) - 2)
    g = np.where(q == 0, lf / tau[1], (np.log(np.maximum(lf, 1e-30)) - lt[q]) / (lt[q + 1] - lt[q]))
    g = np.clip(g, 0, 1)
    k = len(over)
    rows = np.arange(k)
    add = np.zeros((k, 13))
    cov = lf <= tau[-1]
    for p, (r, t_, c) in enumerate(paths):
        w = W[over, p]
        Xq = ST["Xpc"][r[over], t_[over], c[over]]                     # (k, Q, 13)
        use = w > 0
        fin = np.isfinite(Xq[rows, q]).all(axis=1) & np.isfinite(Xq[rows, q + 1]).all(axis=1) & np.isfinite(Xq[:, 0]).all(axis=1)
        cov &= ~use | fin
        Xq = np.nan_to_num(Xq)
        at = Xq[rows, q] + g[:, None] * (Xq[rows, q + 1] - Xq[rows, q])
        add += np.where(use[:, None], w[:, None] * (at - Xq[:, 0]), 0.0)
    D[over[cov]] += add[cov]
    left[over[cov]] = 0.0


def _pick(vals, v, slack):
    """Along the last axis (starts, in any order; NaN where a start has no value): the first
    adjacent pair (k, k + 1) whose values bracket v, and the weight toward k + 1; failing that,
    the nearest start within slack (weight 0 on it). Returns (k, w, ok)."""
    m, n = vals.shape
    rows = np.arange(m)
    a, b = vals[:, :-1], vals[:, 1:]
    with np.errstate(invalid="ignore"):
        br = np.isfinite(a) & np.isfinite(b) & ((a - v[:, None]) * (b - v[:, None]) <= 0) & (a != b)
    has = br.any(axis=1)
    k = np.argmax(br, axis=1)
    lo, hi = a[rows, k], b[rows, k]
    with np.errstate(invalid="ignore"):
        w = np.nan_to_num(np.clip((v - lo) / np.where(hi != lo, hi - lo, 1.0), 0, 1))
    d = np.abs(np.where(np.isfinite(vals), vals, np.inf) - v[:, None])
    near = np.argmin(d, axis=1)
    near_ok = d[rows, near] <= slack
    kn = np.minimum(near, n - 2)
    wn = np.where(near == n - 1, 1.0, 0.0)
    k = np.where(has, k, kn)
    w = np.where(has, w, wn)
    return k, w, has | near_ok


G_SLACK = 0.08             # stage 2: a cell's silicon group may differ this much from its nearest path's
QSE = slice(5, 9)          # Si28 to Ca40: what oxygen burns into, and what sets a path apart


def _stage2(lr, T, X, dt):
    """Oxygen burning: for each start C/O and density row, the start temperature whose path
    passes through the cell's temperature at its oxygen; then the starts whose silicon group
    (Si28-Ca40) there brackets the cell's; eight paths, blended. Past the stage's end within the
    step, the same paths on into silicon burning (up to 1 s)."""
    lv = ST["xol"]
    end = int(np.argmax(lv <= O_OFF))
    m = len(X)
    rows = np.arange(m)
    i, f = _level(lv, X[:, 2])
    gcell = X[:, QSE].sum(axis=1)
    ir, u, inside = _rho_corners(lr)
    NT, NC = ST["To"].shape[1], ST["To"].shape[2]
    jt, jc = np.arange(NT)[None, :, None], np.arange(NC)[None, None, :]
    paths, weights, ok, cok = [], [], inside.copy(), []
    for r, wr in ((ir, 1 - u), (ir + 1, u)):
        rr, ii = r[:, None, None], i[:, None, None]
        Ti = ST["To"][rr, jt, jc, ii]
        Tx = Ti + f[:, None, None] * (ST["To"][rr, jt, jc, ii + 1] - Ti)               # (m, NT, NC)
        Gi = ST["Xo"][rr, jt, jc, ii, QSE].sum(axis=-1)
        Gx = Gi + f[:, None, None] * (ST["Xo"][rr, jt, jc, ii + 1, QSE].sum(axis=-1) - Gi)
        kT, vT, okT = _bracket(np.moveaxis(Tx, 1, 2), np.repeat(T[:, None], NC, 1))   # (m, NC)
        Ga = np.take_along_axis(np.moveaxis(Gx, 1, 2), kT[..., None], -1)[..., 0]
        Gb = np.take_along_axis(np.moveaxis(Gx, 1, 2), kT[..., None] + 1, -1)[..., 0]
        gc = np.where(okT, (1 - vT) * Ga + vT * Gb, np.nan)                           # (m, NC)
        k, w, good = _pick(gc, gcell, G_SLACK)
        rok = good.copy()
        cok.append(rok)
        for c, wc in ((k, 1 - w), (k + 1, w)):
            kt, vt = kT[rows, c], vT[rows, c]
            # a start with no temperature match that carries no weight is harmless
            rok &= okT[rows, c] | (wc <= 0)
            for t_, wt in ((kt, 1 - vt), (kt + 1, vt)):
                paths.append((r, t_, c))
                weights.append(wr * wc * wt)
    tp = np.stack([ST["to"][r, t_, c] for r, t_, c in paths], axis=1)
    Xp = np.stack([ST["Xo"][r, t_, c] for r, t_, c in paths], axis=1)
    W, ok = _rows_fallback(weights, cok, ok)
    okf, D, left = _follow(i, f, tp, Xp, W, dt, end)
    over = np.nonzero(left > 0)[0]
    if len(over):
        tau = ST["tau"]
        lt = np.log(np.maximum(tau, 1e-30))
        Xq = np.stack([ST["Xpo"][r[over], t_[over], c[over]] for r, t_, c in paths], axis=1)   # (k, P, Q, 13)
        w = W[over]
        has = (np.isfinite(Xq).all(axis=(2, 3)) | (w <= 0)).all(axis=1) & (left[over] <= tau[-1])
        q = np.clip(np.searchsorted(tau, left[over]) - 1, 0, len(tau) - 2)
        g = np.where(q == 0, left[over] / tau[1],
                     (np.log(np.maximum(left[over], 1e-30)) - lt[q]) / (lt[q + 1] - lt[q]))
        g = np.clip(g, 0, 1)
        Xq = np.nan_to_num(Xq)
        rr_ = np.arange(len(over))
        at = Xq[rr_, :, q] + g[:, None, None] * (Xq[rr_, :, q + 1] - Xq[rr_, :, q])
        post = (w[..., None] * (at - Xq[:, :, 0])).sum(axis=1)
        kk = over[has]
        D[kk] += post[has]
        left[kk] = 0.0
    ok &= -D[:, 2] >= BIG_STEP * X[:, 2]        # as stage 1: only steps through most of the stage
    return ok & okf, D, left


def _apply(X, D):
    """X plus a path's change, kept nonnegative and normalized (a cell short of a species the path
    burns loses only what it has)."""
    Xn = np.maximum(X + D, 0.0)
    return Xn / Xn.sum(axis=1, keepdims=True)


def _carbon_k():
    """log k(rho, T9), the carbon clock -dX_C/dt = k X_C^2, from the C/O 50/50 path's first
    level (0.45); where that level is not reached within the table's 1e6 s, the bound it sets."""
    ic = int(np.argmin(np.abs(ST["c0"] - 0.5)))
    L1 = int(np.argmax(ST["xcl"] < 0.5 - 1e-9))
    x1 = ST["xcl"][L1]
    t1 = ST["tc"][:, :, ic, L1]
    return np.log((1 / x1 - 1 / 0.5) / np.where(np.isfinite(t1), t1, 1e6))


LOGK = _carbon_k()
FROZEN_DX = 1e-6           # frozen: the carbon a step would burn is below this
FROZEN_DT = 1.0            # and the step no longer than this (the frozen limits below hold to 1 s)


def frozen(lr, T, X, dt):
    """States that do not burn over dt (reference network, 1 s: carbon-free ash, O/Ne and Si
    groups change by less than 1e-8 at T9 < 1.0, and by 2e-6 at T9 < 1.5 up to rho 1e9; carbon
    by k X_C^2 dt, k at the table's coldest column bounding anything colder)."""
    t9 = T / 1e9
    LRs, Ts = ST["log_rho"], ST["T9"]
    fi = np.clip((lr - LRs[0]) / (LRs[1] - LRs[0]), 0, len(LRs) - 1.000001)
    fj = np.clip((t9 - Ts[0]) / (Ts[1] - Ts[0]), 0, len(Ts) - 1.000001)
    i, j = fi.astype(int), fj.astype(int)
    u, v = fi - i, fj - j
    lk = ((1 - u) * (1 - v) * LOGK[i, j] + u * (1 - v) * LOGK[i + 1, j]
          + (1 - u) * v * LOGK[i, j + 1] + u * v * LOGK[i + 1, j + 1])
    cool = (t9 < 1.0) | ((t9 < 1.5) & (lr <= 9.0))
    # carbon-bearing cells are not frozen however slow a step's burning: zeroing every step also
    # stops the slow heating that ends in ignition (fresh C/O at 3.7e8 g/cc and T9 0.66 burned out
    # by 30 ms in the reference and never in the hybrid: L1 1.98, 2026-11-30)
    return ((X[:, 0] <= HE_MAX) & cool & (lr >= LRs[0]) & (lr <= LRs[-1]) & (dt <= FROZEN_DT)
            & (X[:, 1] < C_OFF))


def stage_step(lr, T, X, dt, use_frozen=True):
    """Stages 1 and 2 for each row, along self-heated paths through the cell's own temperature:
    (on, X', time left over at the stage's end). Frozen states (frozen()) are on and unchanged."""
    n = len(X)
    on, Xn, left = np.zeros(n, bool), X.copy(), np.zeros(n)
    if use_frozen:
        on |= frozen(lr, T, X, dt)
    # Helium: stage 1's limit keeps helium-rich fuel off the C/O paths; by oxygen burning the
    # paths themselves hold the helium that photodisintegration frees (a cell leaving carbon
    # burning at 1e9 g/cc and T9 6.8 has over 1%), so stage 2 allows up to HE_MAX2.
    free = ~on
    # stage 1 from T9_ON1 up: near ignition the time to run away is too sensitive to the state for
    # the table's grid (0.1 GK in start temperature, 0.05 in start carbon): fresh C/O at 6.8e7 g/cc
    # and T9 1.51 runs away within 3 ms, but the nearest paths took 9-49 ms to burn the next 2%
    # of carbon and the cell never ignited (L1 2.0; the surrogate, trained on ignitions: 0.02)
    for sel, fn in ((free & (X[:, 0] <= HE_MAX) & (X[:, 1] >= C_OFF) & (T >= T9_ON1 * 1e9), _stage1),
                    (free & (X[:, 0] <= HE_MAX2) & (X[:, 1] < C_OFF) & (X[:, 2] >= O_OFF), _stage2)):
        c = np.nonzero(sel)[0]
        if len(c) == 0:
            continue
        ok, D, lf = fn(lr[c], T[c], X[c], dt[c])
        r = c[ok]
        on[r], Xn[r], left[r] = True, _apply(X[r], D[ok]), lf[ok]
    return on, Xn, left


GL3 = np.linspace(0.005, 0.95, 64)   # stage-3 clock levels: the iron group's mass fraction
HE_MAX3 = 0.5              # stage 3: paths hold their own photodisintegration helium
O_MAX3 = 0.1               # stage 3: oxygen a cell may still hold once silicon burning is under way


def _stage3_levels():
    """The self-heated silicon-burning records keyed by the iron group's fraction g: each path's
    continuation past the oxygen stage (Xpo, Tpo at times TAU after it) read at levels GL3 (the
    first time g reaches each, interpolated between samples; NaN where it never does, or starts
    above it). Time (tg), composition (Xg) and temperature (Tg) at each level."""
    if "Xpo" not in ST or ST["Xpo"].ndim != 5:
        return
    Xq, Tq, tau = ST["Xpo"], ST["Tpo"], ST["tau"]
    g = Xq[..., FE].sum(axis=-1)                                   # (r, t, c, Q)
    gm = np.maximum.accumulate(np.where(np.isfinite(g), g, -np.inf), axis=-1)
    sh = g.shape[:-1]
    tg = np.full(sh + (len(GL3),), np.nan)
    Tg = np.full(sh + (len(GL3),), np.nan)
    Xg = np.full(sh + (len(GL3), 13), np.nan)
    for l, v in enumerate(GL3):
        above = gm >= v
        k = np.argmax(above, axis=-1)
        ok = above.any(axis=-1) & (k > 0)
        k = np.maximum(k, 1)[..., None]
        ga, gb = np.take_along_axis(gm, k - 1, -1)[..., 0], np.take_along_axis(gm, k, -1)[..., 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.clip((v - ga) / (gb - ga), 0, 1)
        f = np.where(ok & np.isfinite(f), f, np.nan)
        tg[..., l] = tau[k[..., 0] - 1] + f * (tau[k[..., 0]] - tau[k[..., 0] - 1])
        Ta, Tb = np.take_along_axis(Tq, k - 1, -1)[..., 0], np.take_along_axis(Tq, k, -1)[..., 0]
        Tg[..., l] = Ta + f * (Tb - Ta)
        Xa = np.take_along_axis(Xq, (k - 1)[..., None], -2)[..., 0, :]
        Xb = np.take_along_axis(Xq, k[..., None], -2)[..., 0, :]
        Xg[..., l, :] = Xa + f[..., None] * (Xb - Xa)
    ST["tg"], ST["Tg"], ST["Xg"] = tg, Tg, Xg


_stage3_levels()


def _tau_at(Xq, tq):
    """Rows' compositions at times tq past the oxygen stage's end, from their samples Xq (k, Q,
    13) at TAU (log-interpolated in time; clamped at the last sample, 1 s, by when the path is at
    its equilibrium). Returns X and whether the samples used are present."""
    tau = ST["tau"]
    lt = np.log(np.maximum(tau, 1e-30))
    tq = np.clip(tq, 0.0, tau[-1])
    q = np.clip(np.searchsorted(tau, tq) - 1, 0, len(tau) - 2)
    g = np.where(q == 0, tq / tau[1], (np.log(np.maximum(tq, 1e-30)) - lt[q]) / (lt[q + 1] - lt[q]))
    g = np.clip(g, 0, 1)
    rows = np.arange(len(tq))
    a, b = Xq[rows, q], Xq[rows, q + 1]
    ok = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    return np.nan_to_num(a) + g[:, None] * np.nan_to_num(b - a), ok


def _stage3(lr, T, X, dt):
    """Silicon burning along the same self-heated paths (each path's own continuation past the
    oxygen stage): per density row, the start temperature whose path passes through the cell's
    temperature at its iron-group fraction (for each start C/O), then the starts whose silicon
    group there brackets the cell's; eight paths, each followed by time from where the cell sits
    on it. The constant-temperature silicon table (path_step) re-projected a cell onto the path
    at its current temperature every step, and near equilibrium at T9 6.5-7.7, where the
    Ni/Fe/He balance moves with temperature, that drifted: one step-test start fell from Ni56
    0.44 to 0.17 by 1e-3 s (2026-11-29)."""
    if "tg" not in ST:
        return np.zeros(len(X), bool), np.zeros_like(X), np.zeros(len(X))
    lv = 1.0 - GL3                       # a decreasing clock for _level
    m = len(X)
    rows = np.arange(m)
    gcell = X[:, FE].sum(axis=1)
    i, f = _level(lv, 1.0 - gcell)
    Gcell = X[:, QSE].sum(axis=1)
    ir, u, inside = _rho_corners(lr)
    NT, NC = ST["Tg"].shape[1], ST["Tg"].shape[2]
    jt, jc = np.arange(NT)[None, :, None], np.arange(NC)[None, None, :]
    paths, weights, ok, cok = [], [], inside & (gcell >= GL3[0]) & (gcell <= GL3[-1]), []
    for r, wr in ((ir, 1 - u), (ir + 1, u)):
        rr, ii = r[:, None, None], i[:, None, None]
        Ti = ST["Tg"][rr, jt, jc, ii]
        Tx = Ti + f[:, None, None] * (ST["Tg"][rr, jt, jc, ii + 1] - Ti)               # (m, NT, NC)
        Gi = ST["Xg"][rr, jt, jc, ii, QSE].sum(axis=-1)
        Gx = Gi + f[:, None, None] * (ST["Xg"][rr, jt, jc, ii + 1, QSE].sum(axis=-1) - Gi)
        kT, vT, okT = _bracket(np.moveaxis(Tx, 1, 2), np.repeat(T[:, None], NC, 1))   # (m, NC)
        Ga = np.take_along_axis(np.moveaxis(Gx, 1, 2), kT[..., None], -1)[..., 0]
        Gb = np.take_along_axis(np.moveaxis(Gx, 1, 2), kT[..., None] + 1, -1)[..., 0]
        gc = np.where(okT, (1 - vT) * Ga + vT * Gb, np.nan)
        k, w, good = _pick(gc, Gcell, G_SLACK)
        rok = good.copy()
        cok.append(rok)
        for c, wc in ((k, 1 - w), (k + 1, w)):
            kt, vt = kT[rows, c], vT[rows, c]
            rok &= okT[rows, c] | (wc <= 0)
            for t_, wt in ((kt, 1 - vt), (kt + 1, vt)):
                paths.append((r, t_, c))
                weights.append(wr * wc * wt)
    W, ok = _rows_fallback(weights, cok, ok)
    D = np.zeros((m, 13))
    for p, (r, t_, c) in enumerate(paths):
        w = W[:, p]
        use = w > 0
        tgp = ST["tg"][r, t_, c]                                       # (m, L)
        t0 = tgp[rows, i] + f * (tgp[rows, i + 1] - tgp[rows, i])      # where the cell sits on this path
        Xq = ST["Xpo"][r, t_, c]                                       # (m, Q, 13)
        Xa, oka = _tau_at(Xq, np.nan_to_num(t0))
        Xb, okb = _tau_at(Xq, np.nan_to_num(t0) + dt)
        ok &= ~use | (np.isfinite(t0) & oka & okb)
        D += np.where(use[:, None], w[:, None] * (Xb - Xa), 0.0)
    return ok, D, np.zeros(m)


def stage3_step(lr, T, X, dt):
    """Stage 3 for each row (carbon and oxygen gone): (on, X', no time left over)."""
    n = len(X)
    on, Xn = np.zeros(n, bool), X.copy()
    # silicon burning well under way may still hold some oxygen (one step-test cell after its
    # first step: O 0.038, the iron group 0.46, He 0.25): the iron group past the first level,
    # and oxygen under O_MAX3
    sel = (X[:, 0] <= HE_MAX3) & (X[:, 1] < C_OFF) & ((X[:, 2] < O_OFF) | ((X[:, 2] < O_MAX3) & (X[:, FE].sum(axis=1) >= GL3[0])))
    c = np.nonzero(sel)[0]
    if len(c):
        ok, D, _ = _stage3(lr[c], T[c], X[c], dt[c])
        r = c[ok]
        on[r], Xn[r] = True, _apply(X[r], D[ok])
    return on, Xn, np.zeros(n)


def _si_step(lr, T, X, dt):
    on, Xn = path_step(lr, T, X, dt)
    return on, Xn, np.zeros(len(X))


def cover_dt(rho, T, X, chunk=2000):
    """Per state, the longest step a table takes from it: inf where a path does (stages 1-3, any
    step), the frozen limit where it is frozen (frozen()), 0 where only the surrogate applies.
    A training pair from the state over dt is the surrogate's when dt > cover_dt."""
    lr = np.log10(np.asarray(rho, dtype=np.float64))
    T, X = np.asarray(T, dtype=np.float64), np.asarray(X, dtype=np.float64)
    out = np.zeros(len(X))
    for a in range(0, len(X), chunk):
        s = slice(a, a + chunk)
        m = len(X[s])
        tiny = np.full(m, 1e-12)
        path = np.zeros(m, bool)
        if STAGES:
            path |= stage_step(lr[s], T[s], X[s], tiny, use_frozen=False)[0]
            # the frozen limit: the step at which the carbon burned reaches FROZEN_DX
            lim = np.zeros(m)
            for d in np.logspace(-12, 0, 49):
                lim = np.where(frozen(lr[s], T[s], X[s], np.full(m, d)), d, lim)
        else:
            lim = np.zeros(m)
        if STAGE3:
            path |= stage3_step(lr[s], T[s], X[s], tiny)[0]
        if SI_TABLE:
            path |= _si_step(lr[s], T[s], X[s], tiny)[0]
        out[s] = np.where(path, np.inf, lim)
    return out


def covered(rho, T, X, chunk=2000):
    """Which states a table steps (any stage): the surrogate is trained on the rest."""
    lr = np.log10(np.asarray(rho, dtype=np.float64))
    T, X = np.asarray(T, dtype=np.float64), np.asarray(X, dtype=np.float64)
    out = np.zeros(len(X), bool)
    stages = ([stage_step] if STAGES else []) + ([stage3_step] if STAGE3 else []) + ([_si_step] if SI_TABLE else [])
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


def hybrid_roll(model, rho, X0, T0, dt, steps, record=0):
    """The hybrid step applied `steps` times with step dt (one, or per row). Returns the final
    (X, T) and, if record > 0, that many states visited on the way, as train.roll does (dagger)."""
    rho = np.asarray(rho, dtype=np.float64)
    lr = np.log10(rho)
    X, T = np.array(X0, dtype=np.float64), np.array(T0, dtype=np.float64)
    n = len(X)
    r_t = torch.tensor(lr, dtype=torch.float32, device=train.dev)
    rho_t = torch.tensor(rho, dtype=torch.float32, device=train.dev)
    stages = ([stage_step] if STAGES else []) + ([stage3_step] if STAGE3 else []) + ([_si_step] if SI_TABLE else [])
    dts = np.broadcast_to(np.asarray(dt, dtype=np.float64), (n,)).copy()
    seen = []
    at = set(np.random.default_rng(2).choice(steps, size=min(record, steps), replace=False).tolist()) if record else set()
    for s in range(steps):
        rem = dts.copy()
        for _pass in range(3):        # carbon -> oxygen -> silicon can all happen in one step
            moved = np.zeros(n, bool)
            for st in stages:
                k = np.nonzero((rem > 0) & ~moved)[0]
                if len(k) == 0:
                    continue
                if st is not _si_step:    # self-heated paths: the cell's own temperature
                    on, Xb, left = st(lr[k], T[k], X[k], rem[k])
                else:                     # the silicon path is at constant T: at the step's mean T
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
        if s in at:
            seen.append(tuple(torch.tensor(a.copy(), dtype=torch.float32) for a in (rho, T, X)))
    return (X, T, seen) if record else (X, T)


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
