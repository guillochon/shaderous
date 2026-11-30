"""How the hybrid step and the surrogate compare on either side of the tables' gates, against the
reference: training pairs (a state and a later one on its trajectory) stepped by the hybrid with a
gate relaxed and by the surrogate alone. Where the two errors cross is where the gate should sit;
where they differ at the gate is the jump a cell sees when it crosses it.

Gates looked at:
  BIG_STEP   stages 1-2 take a step only if it burns this share of the stage's fuel (0.5);
             binned by the share the step burns (from the tables' own step)
  T9_ON1     stage 1 only from T9 >= 2; binned by temperature

    tools/burn/.venv/Scripts/python tools/burn/boundary_check.py [model] [pairs]
"""
import sys

import numpy as np

import qse_proto as q
import train
from score import Half


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "model_dagger_36a.pt"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 60000
    m = train.load_model(name)
    m.net = Half(m.net)
    rho, X, T, t = train.load()
    # train.py's validation trajectories only, which the surrogate was not fitted to
    va = np.random.default_rng(1).permutation(len(rho))[:len(rho) // 20]
    rng = np.random.default_rng(5)
    tr = va[rng.integers(0, len(va), n)]
    i = rng.integers(0, X.shape[1] - 1, n)
    j = i + 1 + (rng.random(n) * (X.shape[1] - 1 - i)).astype(int)
    r, X0, T0, X1 = rho[tr], X[tr, i].astype(np.float64), T[tr, i], X[tr, j].astype(np.float64)
    dt = t[j] - t[i]
    lr = np.log10(r)
    keep = (T0 > 3e8) & (dt > 0) & (X0[:, 1] + X0[:, 2] > 0.05)   # fuel for stages 1-2 left
    r, X0, T0, X1, dt, lr = r[keep], X0[keep], T0[keep], X1[keep], dt[keep], lr[keep]

    # which rows a stage 1-2 path would take with the gates relaxed, and the share it burns
    gates = (q.BIG_STEP, q.BIG_STEP_1, q.T9_ON1, q.T9_ON1_1)

    def relax():
        q.BIG_STEP, q.BIG_STEP_1, q.T9_ON1, q.T9_ON1_1 = -1.0, -1.0 + 1e-9, 0.0, 1e-9

    def restore():
        q.BIG_STEP, q.BIG_STEP_1, q.T9_ON1, q.T9_ON1_1 = gates

    relax()
    wc, Xc, _ = q.carbon_table(lr, T0, X0, dt, r)
    wo, Xo, _ = q.oxygen_table(lr, T0, X0, dt, r)
    restore()
    on = (wc > 0) | (wo > 0)
    Xs = np.where((wc > 0)[:, None], Xc, Xo)
    on_gated = (q.carbon_table(lr, T0, X0, dt, r)[0] >= 1) | (q.oxygen_table(lr, T0, X0, dt, r)[0] >= 1)
    k = np.nonzero(on)[0]
    print(f"{len(X0)} pairs above 0.3 GK with carbon or oxygen; a relaxed stage 1-2 path takes {len(k)}, the gated ones {on_gated.sum()} whole")
    st1 = (wc > 0)[k]
    fuel = np.where(st1, X0[k, 1], X0[k, 2])
    burnt = np.where(st1, X0[k, 1] - Xs[k, 1], X0[k, 2] - Xs[k, 2]) / np.maximum(fuel, 1e-12)

    def err(Xa):
        return np.abs(Xa - X1[k]).sum(axis=1)

    relax()
    Xh, _ = q.hybrid_roll(m, r[k], X0[k], T0[k], dt[k], 1)
    restore()
    q.STAGES, sv = False, q.STAGES
    si, q.SI_TABLE = q.SI_TABLE, False
    Xn, _ = q.hybrid_roll(m, r[k], X0[k], T0[k], dt[k], 1)
    q.STAGES, q.SI_TABLE = sv, si
    eh, en = err(Xh), err(Xn)
    jump = np.abs(Xh - Xn).sum(axis=1)

    def table(label, key, edges, sel):
        print(f"\n{label}")
        print(f"{'bin':>14} {'pairs':>6}  {'path p50':>8} {'p90':>6}  {'net p50':>8} {'p90':>6}  {'|path-net| p50':>14} {'p90':>6}")
        for a, b in zip(edges[:-1], edges[1:]):
            s = sel & (key >= a) & (key < b)
            if s.sum() < 20:
                continue
            print(f"{a:6.2f}-{b:<7.2f} {s.sum():6d}  {np.median(eh[s]):8.3f} {np.quantile(eh[s], .9):6.3f}  "
                  f"{np.median(en[s]):8.3f} {np.quantile(en[s], .9):6.3f}  {np.median(jump[s]):14.3f} {np.quantile(jump[s], .9):6.3f}")

    hot = T0[k] >= 2e9
    edges = np.array([0, .02, .1, .2, .3, .4, .5, .6, .7, .8, .9, .99, 1.01])
    table("stage 1 (carbon), T9 >= 2: by share of carbon burnt in the step (gate 0.5)", burnt, edges, st1 & hot)
    table("stage 2 (oxygen): by share of oxygen burnt in the step (gate 0.5)", burnt, edges, ~st1)
    table("stage 1 (carbon), share burnt >= 0.5: by T9 (gate 2.0)", T0[k] / 1e9,
          np.array([0.8, 1.2, 1.5, 1.8, 2.0, 2.3, 2.7, 3.5, 7.0]), st1 & (burnt >= 0.5))


if __name__ == "__main__":
    main()
