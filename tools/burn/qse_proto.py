"""Prototype of the hybrid burning step (plans/kushnir-feedback.md): the surrogate burns carbon and
oxygen, and silicon burning moves along the reference's own path (qse_table.py) once oxygen is
gone, which composes exactly across step sizes at a fixed temperature.

A step of dt for a cell in the path's range (valid table point, C + O < CO_ON, progress p >= 0):
  1. g = the iron group's mass fraction; p = (g - g0) / (g_eq - g0) at the cell's (rho, T), bilinear
     in the table;
  2. the path's time at p, plus dt, back to a progress p'; the composition is the path's at p'
     (the cell is put on the path at its own iron-group fraction);
  3. the temperature follows the energy released (train.heat), and steps 1-2 are taken again at the
     mean of the old and new temperatures.
Other cells take the surrogate's step.

    tools/burn/.venv/Scripts/python tools/burn/qse_proto.py model.pt     (Kushnir's cases and stepscore's starts)
"""
import sys

import numpy as np
import torch

import train

TAB = dict(np.load(train.HERE / "qsetable.npz"))   # decompressed once: an NpzFile reads on every access
LR, T9G, PS = TAB["log_rho"], TAB["T9"], TAB["p"]
FE = slice(9, 13)          # the iron group, the path's progress variable (qse_table.py)
CO_ON = 0.03               # carbon + oxygen below this: on the path (the table's paths start at 0.02)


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
    j, g = locate(lt, np.log(np.exp(l_star) + dt))             # where it is dt later
    Xk = Xp[k, j] + g[:, None] * (Xp[k, j + 1] - Xp[k, j])
    Xn[k] = np.maximum(Xk, 0)
    return on, Xn


def heat_np(X0, X1, rho, T):
    D = torch.tensor(X1 - X0, dtype=torch.float64, device=train.dev)
    with torch.no_grad():
        return train.heat(D.float(), torch.tensor(X1, dtype=torch.float32, device=train.dev),
                          torch.tensor(rho, dtype=torch.float32, device=train.dev),
                          torch.tensor(T, dtype=torch.float32, device=train.dev)).double().cpu().numpy()


def hybrid_roll(model, rho, X0, T0, dt, steps):
    rho = np.asarray(rho, dtype=np.float64)
    lr = np.log10(rho)
    X, T = np.array(X0, dtype=np.float64), np.array(T0, dtype=np.float64)
    r_t = torch.tensor(lr, dtype=torch.float32, device=train.dev)
    ld = torch.full_like(r_t, float(np.log10(dt)))
    rho_t = torch.tensor(rho, dtype=torch.float32, device=train.dev)
    for _ in range(steps):
        on, Xa = path_step(lr, T, X, dt)
        Ta = heat_np(X, Xa, rho, T)                            # predictor (path rows)
        on2, Xb = path_step(lr, 0.5 * (T + Ta), X, dt)         # corrector at the mean temperature
        on = on & on2
        # one temperature solve for every row: the path's change, or the surrogate's step
        Xt = torch.tensor(X, dtype=torch.float32, device=train.dev)
        Tt = torch.tensor(T, dtype=torch.float32, device=train.dev)
        D = torch.tensor(Xb - X, dtype=torch.float32, device=train.dev)
        off = ~on
        if off.any():
            o = torch.tensor(off, device=train.dev)
            with torch.no_grad():
                D[o] = model(r_t[o], torch.log10(Tt[o]), ld[o], Xt[o])
        with torch.no_grad():
            X1 = (Xt + D).clamp_min(0.0)
            T1 = train.heat(D, X1, rho_t, Tt)
        X1, T1 = X1.double().cpu().numpy(), T1.double().cpu().numpy()
        X = np.where(on[:, None], Xb, X1)                      # path rows keep double precision
        T = T1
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
