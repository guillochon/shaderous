"""Write the hybrid burning step's tables (qse_proto.py) into the simulator, and steps of the
hybrid computed here that the GPU's is tested against.

    src/burn/hybrid_tables.bin   the tables, gzipped: the silicon path table (qsetable.npz) and
                                 stage 2, the oxygen paths (qsestages.npz, as qse_proto fills
                                 them: _fill_stage2_starts), in the layout below
    src/burn/hybrid_meta.ts      their layout, grids and the hybrid's constants (qse_proto's)
    src/burn/hybrid_cases.json   single hybrid steps and rollouts at several steps (validation
                                 burn-hybrid), from qse_proto.hybrid_roll with the network
                                 export_net.py writes

export_net.py runs this after writing the network (the cases depend on it), so one export
regenerates everything. Alone:

    tools/burn/.venv/Scripts/python tools/burn/export_hybrid.py [model.pt]

The layout (little-endian 32-bit words; offsets in words, in hybrid_meta.ts):
  SI_VALID, SI_G0, SI_GE        (15 x 41) f32: the silicon table's nodes (rho, T9): a path or not,
                                the iron group at its start and at equilibrium
  SI_T, SI_GFE                  (15 x 41 x 48) f32: each node's path, time and iron group at each
                                of its points (0 at an invalid node)
  SI_X                          (15 x 41 x 48 x 13) f32: its composition
  O_SEL                         (13 rho x 17 start C x 48 levels x 63 start T) pairs (T, G) f32:
                                each oxygen path's temperature and silicon group (Si28 to Ca40) at
                                each oxygen level up to the stage's end; T = -1 where it has none
  O_ID                          (13 x 63 x 17) u32: each path's record (index into O_PATH), or
                                0xffffffff where its record does not run from some level to the
                                stage's end (no step can follow it)
  O_PATH                        per record 4 words: its first level, then offsets of its rows in
                                O_DUR (f32 per level), O_X (7 words per level) and O_XPO (7 words
                                per time; 0xffffffff where the path's continuation has gaps)
  O_DUR                         per record and level from its first to the end: the time to the
                                next level (seconds; 0 at the end). Durations, not times since the
                                path's start: those reach 1e3 s on slow paths, where single
                                precision could not resolve a step of 1e-6 s
  O_X                           per record and level: the 13 mass fractions as 16-bit fractions of
                                1 (two to a word, the 14th half 0), rounded so that each level's
                                sum to exactly 65535 (no mass made or lost by the rounding)
  O_XPO                         per record: its states past the stage's end at the first QN times
                                of qsestages' tau (to 0.01 s, the longest network step), as O_X
  O_TAU                         those QN times (f32)
The file holds them gzipped after regrouping their bytes (encode), which takes it from 17.6 to
about 11 MB.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch

import train

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "src" / "burn" / "hybrid_tables.bin"
META = ROOT / "src" / "burn" / "hybrid_meta.ts"
CASES = ROOT / "src" / "burn" / "hybrid_cases.json"
QN = 57                    # continuation times kept: tau[56] = 0.01 s


def unorm(X):
    """Mass fractions (..., 13) as 16-bit fractions of 1, each row summing to round(65535 sum):
    rounded down, and the remainder given to the largest fractional parts."""
    X = np.clip(np.nan_to_num(X), 0.0, 1.0)
    s = X * 65535.0
    lo = np.floor(s)
    want = np.round(s.sum(axis=-1))
    short = (want - lo.sum(axis=-1)).astype(int)
    order = np.argsort(-(s - lo), axis=-1)
    add = np.zeros_like(lo)
    rank = np.argsort(order, axis=-1)
    add[rank < short[..., None]] = 1.0
    q = (lo + add).astype(np.uint32)
    return np.minimum(q, 65535)


def pack16(q):
    """(..., 13) u16 values as (..., 7) words, two to a word, low half first."""
    q = np.concatenate([q, np.zeros(q.shape[:-1] + (1,), np.uint32)], axis=-1)
    return (q[..., 0::2] | (q[..., 1::2] << 16)).astype(np.uint32)


def encode(words, kinds):
    """The file's bytes before gzip: each part's words with its bytes regrouped so that gzip finds
    the repeats (a part's lowest bytes first, then the next, ...), and the 16-bit fractions of
    O_X and O_XPO as differences from the row before (rows of 14), low bytes then high. Undone by
    src/burn/hybrid.ts (decodeTables)."""
    out = []
    for w, k in zip(words, kinds):
        if k == "x":
            h = w.view("<u2").reshape(-1, 14).astype(np.int64)
            d = (np.diff(h, axis=0, prepend=0) & 0xFFFF).astype("<u2")
            out += [(d & 255).astype(np.uint8).ravel(), (d >> 8).astype(np.uint8).ravel()]
        else:
            out.append(w.astype("<u4").view(np.uint8).reshape(-1, 4).T.ravel())
    return np.concatenate(out).tobytes()


def build():
    import qse_proto as q
    TAB, ST = q.TAB, q.ST
    words, kinds, off = [], [], {}
    n = [0]

    def put(name, a, kind):
        a = np.ascontiguousarray(a)
        w = a.astype("<f4").view("<u4") if kind == "f" else a.astype("<u4")
        off[name] = n[0]
        words.append(w.ravel())
        kinds.append("x" if name in ("O_X", "O_XPO") else "w")
        n[0] += w.size

    valid = TAB["valid"]
    put("SI_VALID", valid.astype(np.float32), "f")
    put("SI_G0", np.nan_to_num(TAB["g0"]), "f")
    put("SI_GE", np.nan_to_num(TAB["ge"]), "f")
    Xs = np.nan_to_num(TAB["X"])
    put("SI_T", np.nan_to_num(TAB["t"]), "f")
    put("SI_GFE", Xs[..., q.FE].sum(axis=-1), "f")
    put("SI_X", Xs, "f")

    lv = ST["xol"]
    end = int(np.argmax(lv <= q.O_OFF))
    L = end + 1
    to, Xo, To = ST["to"][..., :L], ST["Xo"][..., :L, :], ST["To"][..., :L]
    NR, NT, NC = to.shape[:3]
    fin = np.isfinite(to)
    G = Xo[..., q.QSE].sum(axis=-1)
    sel = np.stack([np.where(fin, To, -1.0), np.where(fin, G, 0.0)], axis=-1)    # (r, t, c, l, 2)
    put("O_SEL", sel.transpose(0, 2, 3, 1, 4), "f")                              # (r, c, l, t, 2)
    first = np.argmax(fin, axis=-1)
    usable = fin[..., -1] & fin.any(axis=-1)                                     # no holes: first..end
    xpo_ok = np.isfinite(ST["Xpo"]).all(axis=(-1, -2))
    ids = np.full((NR, NT, NC), 0xFFFFFFFF, np.uint64)
    path, dur, xs, xpo = [], [], [], []
    nd = nx = npo = 0
    for r, t_, c in zip(*np.nonzero(usable)):
        a = int(first[r, t_, c])
        ids[r, t_, c] = len(path)
        tt = to[r, t_, c, a:]
        d = np.append(np.diff(tt), 0.0)
        assert (d >= 0).all(), (r, t_, c)
        po = 0xFFFFFFFF
        if xpo_ok[r, t_, c]:
            po = npo
            xpo.append(pack16(unorm(ST["Xpo"][r, t_, c, :QN])))
            npo += QN * 7
        path.append([a, nd, nx, po])
        dur.append(d)
        xs.append(pack16(unorm(Xo[r, t_, c, a:])))
        nd += len(d)
        nx += len(d) * 7
    put("O_ID", ids, "u")
    put("O_PATH", np.array(path, np.uint64), "u")
    put("O_DUR", np.concatenate(dur), "f")
    put("O_X", np.concatenate(xs), "u")
    put("O_XPO", np.concatenate(xpo), "u")
    put("O_TAU", ST["tau"][:QN], "f")
    data = encode(words, kinds)
    meta = {
        "offsets": off, "words": n[0], "encoding": dict(zip(off, kinds)),
        "si": {"logRho": [float(TAB["log_rho"][0]), float(TAB["log_rho"][1] - TAB["log_rho"][0]), len(TAB["log_rho"])],
               "T9": [float(TAB["T9"][0]), float(TAB["T9"][1] - TAB["T9"][0]), len(TAB["T9"])], "points": int(TAB["t"].shape[-1])},
        "o": {"logRho": [float(ST["log_rho"][0]), float(ST["log_rho"][1] - ST["log_rho"][0]), NR], "starts": [NT, NC],
              "levels": [float(np.log(lv[0])), float(np.log(lv[1] / lv[0])), len(lv)], "end": end, "paths": len(path),
              "tauN": QN},
        "c": {k: float(getattr(q, k)) for k in (
            "CO_ON", "CO_ON_1", "HE_SLACK_SI", "P_OFF", "SI_RELAX", "C_OFF", "O_OFF", "HE_MAX", "HE_MAX_1", "HE_MAX2",
            "HE_MAX2_1", "BIG_STEP", "BIG_STEP_1", "SLACK_1", "EDGE_1", "G_SLACK", "FROZEN_DT")},
    }
    assert q.STAGES and not q.CARBON and not q.STAGE3 and q.SI_TABLE and q.SI_DELTA and q.SI_TAU_ABS, \
        "the simulator has the default hybrid: QSE_* environment settings must be unset"
    return data, meta


def write_tables():
    data, meta = build()
    BIN.write_bytes(gzip.compress(data, 9, mtime=0))
    META.write_text(
        "// Generated by tools/burn/export_hybrid.py from qsetable.npz and qsestages.npz: do not edit.\n"
        "// The layout of hybrid_tables.bin (offsets in 32-bit words; its docstring describes each part),\n"
        "// the tables' grids (first value, spacing, count) and the hybrid step's constants\n"
        "// (tools/burn/qse_proto.py). Used by src/burn/hybrid.ts.\n"
        f"export const HYBRID_META = {json.dumps(meta)} as const;\n", encoding="utf-8")
    print(f"wrote {BIN} ({BIN.stat().st_size / 1e6:.1f} MB, {4 * meta['words'] / 1e6:.1f} MB unpacked; "
          f"{meta['o']['paths']} oxygen paths) and {META}")


def write_cases(model):
    """Single steps from held-out states, and rollouts of starts at several steps to 1 ms, by
    qse_proto.hybrid_roll with `model` (its weights as the simulator has them)."""
    import qse_proto as q
    model.eval()
    rng = np.random.default_rng(5)
    tt = np.load(train.HERE / "targets_test.npz")
    sr = np.load(train.HERE / "stepref.npz")
    # single steps: states along the held-out trajectories of every kind, steps 1e-7 to 1e-2 s
    i = rng.choice(len(tt["rho"]), size=256, replace=False)
    k = rng.integers(0, tt["X"].shape[1] - 1, size=256)
    rho, X, T = tt["rho"][i], tt["X"][i, k], tt["T"][i, k]
    keep = T >= 1e8
    rho, X, T, kind = rho[keep], X[keep], T[keep], tt["kind"][i][keep]
    X = X.astype(np.float32).astype(np.float64)
    X /= X.sum(axis=1, keepdims=True)
    dt = 10 ** rng.uniform(-7, -2, size=len(rho))
    # and oxygen burning, which few of those reach: states the oxygen table takes a share of
    rr = np.repeat(tt["rho"], tt["X"].shape[1])
    Xa, Ta = tt["X"].reshape(-1, 13), tt["T"].reshape(-1)
    ka = np.repeat(tt["kind"], tt["X"].shape[1])
    c = np.nonzero((Xa[:, 1] < q.C_OFF) & (Xa[:, 2] > q.O_OFF) & (Ta >= 1e8))[0]
    c = rng.permutation(c)[:4000]
    dc = 10 ** rng.uniform(-6, -2, size=len(c))
    wo = q.oxygen_table(np.log10(rr[c]), Ta[c], Xa[c], dc, rr[c])[0]
    c, dc = c[wo > 0][:128], dc[wo > 0][:128]
    rho, X, T, kind = np.concatenate([rho, rr[c]]), np.concatenate([X, Xa[c]]), np.concatenate([T, Ta[c]]), np.concatenate([kind, ka[c]])
    dt = np.concatenate([dt, dc])
    X = X.astype(np.float32).astype(np.float64)
    X /= X.sum(axis=1, keepdims=True)
    X1, T1 = q.hybrid_roll(model, rho, X, T, dt, 1)
    w = q.table_weights(rho, T, X, dt)
    steps = [{"rho": float(a), "T": float(b), "dt": float(c), "X": x.tolist(), "kind": int(kd), "X1": y.tolist(),
              "T1": float(t1), "w": ww.tolist()} for a, b, c, x, kd, y, t1, ww in zip(rho, T, dt, X, kind, X1, T1, w)]
    # rollouts: C/O and Si/S ash (stepref.npz), hot C/O and NSE mixtures (targets_test.npz)
    starts = []
    for kd in (0, 1):
        for j in np.nonzero(sr["kind"] == kd)[0][:12]:
            starts.append((sr["rho"][j], sr["T0"][j], sr["X0"][j], ["co", "sis"][kd]))
    for kd, name in ((2, "hotco"), (3, "nse")):
        for j in np.nonzero(tt["kind"] == kd)[0][:12]:
            starts.append((tt["rho"][j], tt["T"][j, 0], tt["X"][j, 0], name))
    rho = np.array([s[0] for s in starts])
    T0 = np.array([s[1] for s in starts])
    X0 = np.array([s[2] for s in starts]).astype(np.float32).astype(np.float64)
    X0 /= X0.sum(axis=1, keepdims=True)
    rolls = []
    for dt in (3e-6, 1e-5, 3e-5, 1e-4, 1e-3):
        n = int(round(1e-3 / dt))
        Xe, Te = q.hybrid_roll(model, rho, X0, T0, dt, n)
        rolls.append({"dt": dt, "steps": n, "X": Xe.tolist(), "T": Te.tolist()})
        print(f"hybrid rollout, step {dt:g} s: done", flush=True)
    CASES.write_text(json.dumps({
        "steps": steps,
        "starts": [{"rho": float(r), "T": float(t), "X": x.tolist(), "kind": s[3]} for r, t, x, s in zip(rho, T0, X0, starts)],
        "rolls": rolls, "tables": ["frozen", "oxygen", "silicon"]}))
    print(f"wrote {len(steps)} single steps and {len(starts)} rollouts at {len(rolls)} steps to {CASES}")


def main():
    write_tables()
    name = sys.argv[1] if len(sys.argv) > 1 else None
    if name:
        model = train.load_model(name)
        with torch.no_grad():
            for p in model.parameters():
                p.copy_(p.half().float())
        write_cases(model)


if __name__ == "__main__":
    main()
