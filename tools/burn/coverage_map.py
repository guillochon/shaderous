"""Which part of the hybrid burning step handles which states: a map over density and temperature,
one row of panels per dominant species group and one column per step size, each cell coloured by
the handler of most of the training states in it (data/*.npz, a random sample; since 2026-12-01
burned with the ions' Coulomb energy).

Handlers, in the order the hybrid tries them (qse_proto.tables(); a state in a blend band is
counted for the part with the largest share). By default (the simulator's hybrid step):
  frozen            carbon-free states too cool to burn in the step (qse_proto.frozen)
  oxygen path       stage 2, self-heated oxygen burning (a step through half the oxygen)
  silicon table     the constant-temperature silicon path (qse_table.py): the path's change over
                    the step, and a pull toward the path's mix with tau = 1e-4 s
  network           the surrogate (everything else, carbon burning included)
and only when turned on (both made the step and general scores worse, 2026-12-02):
  carbon path       stage 1, self-heated carbon burning (QSE_CARBON=1)
  self-heated Si    stage 3, the experimental self-heated silicon stage (QSE_STAGE3=1)
The legend lists only the handlers of the run's settings; each keeps its colour whatever is on.

    tools/burn/.venv/Scripts/python tools/burn/coverage_map.py [samples]     (writes coverage_map.png)
"""
import sys

import numpy as np

import qse_proto as q
import train

# Every handler, in the order the hybrid tries them, with its fixed colour (validated categorical
# slots, dataviz: colour follows the handler, not its rank). The network is last.
ALL = [("frozen_table", "frozen", "#eda100"), ("carbon_table", "carbon path", "#2a78d6"),
       ("oxygen_table", "oxygen path", "#eb6834"), ("stage3_table", "self-heated Si", "#008300"),
       ("silicon_table", "silicon table", "#1baf7a"), (None, "network", "#e87ba4")]
ACTIVE = {t.__name__ for t in q.tables()}
HANDLERS = [label for name, label, _ in ALL if name is None or name in ACTIVE]
COLORS = [colour for name, _, colour in ALL if name is None or name in ACTIVE]
GROUPS = [("He", [0]), ("C", [1]), ("O, Ne, Mg", [2, 3, 4]), ("Si to Ca", [5, 6, 7, 8]), ("Ti to Ni", [9, 10, 11, 12])]
DTS = [1e-5, 1e-3]


def handler(lr, T, X, dt, chunk=2000):
    """Index into HANDLERS for each row at step dt: the part of the blend with the largest share
    (table k's share is its weight times what the tables before it leave; the network has the rest)."""
    W = q.table_weights(10 ** lr, T, X, dt, chunk)
    col = {name: HANDLERS.index(label) for name, label, _ in ALL if name in ACTIVE}
    share = np.zeros((len(X), len(HANDLERS)))
    rest = np.ones(len(X))
    for k, tab in enumerate(q.tables()):
        e = W[:, k] * rest
        rest = rest - e
        share[:, col[tab.__name__]] += e
    share[:, -1] = rest
    return np.argmax(share, axis=1)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 150000
    rho, X, T, t = train.load()
    rng = np.random.default_rng(3)
    tr = rng.integers(0, len(rho), n)
    k = rng.integers(0, X.shape[1], n)
    r, Xs, Ts = rho[tr], X[tr, k], T[tr, k]
    lr = np.log10(r)
    grp = np.argmax(np.stack([Xs[:, idx].sum(axis=1) for _, idx in GROUPS], axis=1), axis=1)
    hs = {dt: handler(lr, Ts, Xs, dt) for dt in DTS}

    lrb = np.arange(4.0, 10.01, 0.25)
    ltb = np.linspace(np.log10(5e7), np.log10(1.2e10), 33)
    cmap = ListedColormap(COLORS)
    fig, axes = plt.subplots(len(GROUPS), len(DTS), figsize=(9.5, 15), sharex=True, sharey=True,
                             constrained_layout=True)
    for gi, (gname, _) in enumerate(GROUPS):
        m = grp == gi
        for di, dt in enumerate(DTS):
            ax = axes[gi, di]
            h = hs[dt][m]
            counts = np.zeros((len(HANDLERS), len(ltb) - 1, len(lrb) - 1))
            for c in range(len(HANDLERS)):
                counts[c], _, _ = np.histogram2d(np.log10(Ts[m][h == c]), lr[m][h == c], bins=[ltb, lrb])
            tot = counts.sum(axis=0)
            major = np.where(tot >= 5, np.argmax(counts, axis=0), np.nan)
            ax.pcolormesh(lrb, ltb, major, cmap=cmap, vmin=-0.5, vmax=len(HANDLERS) - 0.5,
                          edgecolors="#fcfcfb", linewidth=0.3)
            share = [(h == c).mean() for c in range(len(HANDLERS))]
            ax.set_title(f"{gname} dominant, step {dt:g} s  ({m.sum():,} states)", fontsize=9, loc="left")
            ax.text(0.98, 0.03, "\n".join(f"{HANDLERS[c]} {share[c]:.0%}" for c in range(len(HANDLERS)) if share[c] >= 0.005),
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="#3a3a38",
                    bbox=dict(facecolor="#fcfcfb", edgecolor="none", alpha=0.85, pad=2))
            ax.set_yticks(np.log10([1e8, 3e8, 1e9, 3e9, 1e10]), ["0.1", "0.3", "1", "3", "10"])
            ax.tick_params(labelsize=8, colors="#5a5a57")
            for sp in ax.spines.values():
                sp.set_color("#d8d7d2")
            if di == 0:
                ax.set_ylabel("T (GK)", fontsize=8, color="#3a3a38")
            if gi == len(GROUPS) - 1:
                ax.set_xlabel("log10 density (g/cm³)", fontsize=8, color="#3a3a38")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS]
    fig.legend(handles, HANDLERS, loc="outside lower center", ncol=len(HANDLERS), fontsize=9, frameon=False)
    fig.suptitle("Which part of the hybrid burning step takes each training state\n"
                 f"({len(rho):,} trajectories, burned with the ions' Coulomb energy)\n"
                 "cell colour: the handler of most states in it; blank: under 5 states", fontsize=10)
    fig.savefig("coverage_map.png", dpi=130, facecolor="#fcfcfb")
    print("coverage_map.png written;", {dt: {HANDLERS[c]: round(float((hs[dt] == c).mean()), 3) for c in range(len(HANDLERS))} for dt in DTS})


if __name__ == "__main__":
    main()
