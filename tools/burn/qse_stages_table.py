"""Carbon and oxygen burning as paths: the stage-1 and stage-2 tables of the hybrid burning step
(Townsley et al. 2016's first two stages; the Kushnir feedback; docs/numerics.md, Hybrid step; silicon burning, the third,
is qse_table.py).

What the reference network does at a fixed (rho, T) (qse_stages_check.py, qse_deltas_check.py):
  carbon:  -dX_C/dt is a function of X_C alone for every start (within 3-5%), so X_C is a clock;
           what carbon burns into depends on the start's O/C ratio;
  oxygen:  once carbon is gone, -dX_O/dt is a function of X_O alone (within 3%), and the change of
           composition per unit of oxygen burned is the same for every start (L1 0.001-0.03 below
           X_O 0.15), the iron group a spectator.
But carbon and oxygen burning heat the gas by GK within a step: above T9 ~3 carbon burns out in
under a microsecond, and a constant-temperature path, even at the mean of the temperatures before
and after a step, misses the runaway (one 1e-6 s step at 1e8 g/cc from T9 2.5: L1 1.7 against
the reference, which reaches T9 6.7). So the paths here are self-heated, at constant density as
in Shaderous (burner.py's heating): at a fixed density a burn is autonomous, so a cell on a path
stays on it over any step, and a cell is put on the path through its own temperature and clock.

For each density, start temperature T9 and start carbon C0S (the rest oxygen): a self-heated burn
until oxygen is below O_END, or T_MAX. Stored for stage 1 at carbon levels XCL: time, composition
and temperature when X_C first falls below each (NaN above the start's carbon or where it never
gets there; the start's own carbon is a level); for stage 2, the same burns after X_C < C_OFF at
oxygen levels XOL, and past the stage's end (X_O = O_OFF) the same path for 1 s more, at times
TAU after it; and past carbon's end (X_C = C_OFF), the same path at times TAU after that. Stage 2 takes every start, not only the most oxygen-rich: a cell that leaves carbon
burning at high density is cooler at its oxygen than any path from the oxygen-rich start (1e9
g/cc from T9 2: T9 6.8 at X_O 0.42, against 7.1 and up), and is put on the paths of its own kind.

    tools/burn/.venv/Scripts/python tools/burn/qse_stages_table.py          (writes qsestages.npz)
    tools/burn/.venv/Scripts/python tools/burn/qse_stages_table.py time     (times one grid point)
"""
import hashlib
import os
import sys
import time
import multiprocessing
from multiprocessing import Pool

import numpy as np

LOG_RHO = np.arange(4.0, 10.01, 0.5)
T9 = np.round(np.arange(0.8, 7.01, 0.1), 2)   # start temperatures; most training states with carbon are below 1.5
C0S = np.round(np.arange(0.1, 0.91, 0.05), 2)            # start carbon; the rest oxygen
# stage-1 carbon levels: log-spaced, plus each start's own carbon (a fresh cell sits on its path's first level)
XCL = np.unique(np.concatenate([np.logspace(np.log10(0.9), np.log10(0.005), 48), C0S]))[::-1]
XOL = np.logspace(np.log10(0.9), np.log10(0.01), 56)    # stage-2 oxygen levels
C_OFF = 0.01               # carbon below this: stage 2
O_END = 0.008              # the oxygen path runs until oxygen is below this
T_MAX = 1e6                # long enough that carbon burns out at T9 ~ 0.8 at high density
O_OFF = 0.02               # the oxygen stage's end (qse_proto.O_OFF)
WALL = 30.0                # seconds of wall clock for the continuation
# and for the burn itself: a few solves crawl near the burner's 1e10 K cap, storing millions of
# steps (14 workers at 1.1-1.4 GB each ran the machine out of memory twice, 2026-11-29)
WALL_MAIN = 60.0
POOL = int(os.environ.get("QSE_POOL", "10"))   # workers (QSE_POOL on a cluster node): 10 of 16 logical cores at normal priority leaves room for the desktop (2026-11-29)
TAU = np.concatenate([[0.0], np.logspace(-13, 0, 66)])   # times past the oxygen stage's end


def levels(x, t, Z, lv):
    """Time and state Z (composition and temperature) when x first falls below each level,
    interpolated between samples in log x (NaN where it never does or starts below)."""
    tl = np.full(len(lv), np.nan)
    Zl = np.full((len(lv), Z.shape[1]), np.nan)
    for i, v in enumerate(lv):
        if abs(v - x[0]) < 1e-9:          # the start itself
            tl[i], Zl[i] = t[0], Z[0]
            continue
        k = int(np.argmax(x < v))
        if x[k] >= v or k == 0 or x[0] < v:
            continue
        a, b = np.log(max(x[k - 1], 1e-30)), np.log(max(x[k], 1e-30))
        f = (np.log(v) - a) / (b - a) if b < a else 1.0
        tl[i] = t[k - 1] + f * (t[k] - t[k - 1])
        Zl[i] = Z[k - 1] + f * (Z[k] - Z[k - 1])
    return tl, Zl


def one(args):
    import burner
    from scipy.integrate import solve_ivp
    from nse import A
    lr, t9, c0 = args
    rho, T = 10.0 ** lr, t9 * 1e9
    X0 = burner.composition(c12=c0, o16=1.0 - c0)

    def stop(t, s, *a):
        return s[2] * A[2] - O_END
    stop.terminal = True
    try:   # the solver's own steps: a runaway takes nanoseconds, which fixed output times skip
        s = solve_ivp(burner._rhs, (0, T_MAX), np.append(X0 / A, T), method="BDF", args=(rho, time.monotonic() + WALL_MAIN),
                      rtol=1e-8, atol=np.append(np.full(len(A), 1e-14), 1.0), events=stop)
    except Exception:  # noqa: BLE001
        return None
    t = s.t
    X = (np.maximum(s.y[:-1], 0) * A[:, None]).T
    X /= X.sum(axis=1, keepdims=True)
    Z = np.concatenate([X, s.y[-1][:, None]], axis=1)       # composition and temperature
    tc, Zc = levels(X[:, 1], t, Z, XCL)

    def after(t_start):
        """The path's state at t_start + TAU: from the burn's own steps, and past its end (the
        oxygen stop) by integrating on, output only at the sample times and under a wall-clock
        limit (near the burner's 1e10 K cap the solver can crawl; storing every step held 1.4 GB
        per worker, 2026-11-29). None where it cannot be had."""
        tq = t_start + TAU
        late = tq > t[-1]
        Zq = np.empty((len(tq), Z.shape[1]))
        Zq[~late] = np.stack([np.interp(tq[~late], t, Z[:, c]) for c in range(Z.shape[1])], axis=1)
        if not late.any():
            return Zq
        if s.status != 1:          # the burn ran to T_MAX without its oxygen stop
            return None
        try:
            s2 = solve_ivp(burner._rhs, (t[-1], tq[-1]), s.y[:, -1], method="BDF",
                           args=(rho, time.monotonic() + WALL), rtol=1e-8,
                           atol=np.append(np.full(len(A), 1e-14), 1.0), t_eval=tq[late])
        except Exception:  # noqa: BLE001
            return None
        if not s2.success or len(s2.t) != late.sum():
            return None
        X2 = (np.maximum(s2.y[:-1], 0) * A[:, None]).T
        X2 /= X2.sum(axis=1, keepdims=True)
        Zq[late] = np.concatenate([X2, s2.y[-1][:, None]], axis=1)
        return Zq

    # past carbon's end (X_C = C_OFF), by time: a cell that finishes carbon burning within a step
    # follows its own paths on, and the oxygen record cannot serve, since oxygen can rise first
    # (neon burning into it) before it falls
    e1 = int(np.argmax(XCL <= C_OFF))
    Zpc = after(tc[e1]) if np.isfinite(tc[e1]) else None
    to = Zo = Zp = None
    done = X[:, 1] < C_OFF
    if done.any():
        k0 = int(np.argmax(done))
        to, Zo = levels(X[k0:, 2], t[k0:], Z[k0:], XOL)
        e = int(np.argmax(XOL <= O_OFF))
        if np.isfinite(to[e]):
            # past the oxygen stage's end, the same path on into silicon burning (a cell that
            # reaches the end within a step stays on its own path)
            Zp = after(to[e])
    return tc, Zc, to, Zo, Zp, Zpc


def no_eco():
    """Opt this process out of Windows power throttling (EcoQoS). Windows 11 confines background
    low-priority processes to the efficiency cores: on 2026-11-29, with another program in the
    foreground, 14 below-normal workers shared the i5-12600K's 4 E-cores at 0.2 core each and the
    build ran ten times slower. The priority stays below normal, so the machine stays responsive;
    only the confinement goes. A per-process setting (SetProcessInformation), not a system one."""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]
    st = State(1, 1, 0)          # PROCESS_POWER_THROTTLING_EXECUTION_SPEED controlled, and off
    k32 = ctypes.windll.kernel32
    k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(st), ctypes.sizeof(st))  # 4: ProcessPowerThrottling


def init():
    """Compile the network in each worker (dagger.init does the same, but importing dagger
    loads torch and the training code: about 1 GB per worker, which this build cannot spare)."""
    no_eco()
    from gen_data import pin_fast_cores
    pin_fast_cores()
    import burner
    burner.burn(burner.composition(c12=0.5, o16=0.5), 1e7, 3e9, 1e-6)


def _indexed(a):
    """one() by job index; a burn that raises counts as failed rather than ending the build."""
    try:
        return a[0], one(a[1])
    except Exception as e:  # noqa: BLE001
        print(f"burn {a[1]} failed: {e!r}", flush=True)
        return a[0], None


CKPT = "qsestages_ckpt.pkl"   # finished burns, so a stopped build resumes where it was
LOST_AFTER = 4 * (WALL_MAIN + WALL)   # a burn not back by then was lost with its worker


def _code():
    """The checkpoint is good only for the same burns: the burn's code and the grids (an edit to
    the runner or the pool setup must not throw the finished burns away)."""
    import inspect
    import burner
    import helm
    # the reference's heating too: the burner's right-hand side and the equation of state
    # (the Coulomb terms, 2026-12-01, changed every burn without changing this file)
    parts = [inspect.getsource(levels), inspect.getsource(one), inspect.getsource(burner._rhs), inspect.getsource(helm), repr(helm.COULOMB)]
    parts += [repr(np.asarray(a).tolist()) for a in (LOG_RHO, T9, C0S, XCL, XOL, TAU)]
    parts += [repr((C_OFF, O_END, O_OFF, T_MAX, WALL, WALL_MAIN))]
    return hashlib.sha1("".join(parts).encode()).hexdigest()


CODE = _code()


def _run(jobs):
    """Every job through a pool, robustly: results appended to CKPT every 200 (a restart
    skips them), and a job whose result never comes back (its worker died: Pool then waits
    forever, which hung the build at 13000 of 13923 on 2026-11-29) counted as failed after
    LOST_AFTER seconds, and the pool torn down at the end rather than joined."""
    import pickle
    from gen_data import workers
    out = [None] * len(jobs)
    done = set()
    # the checkpoint is a stream: a header, then each batch of new results appended (rewriting
    # every result each time grew to hundreds of MB and slowed the build threefold)
    if os.path.exists(CKPT):
        try:
            with open(CKPT, "rb") as fh:
                head = pickle.load(fh)
                if head.get("n") == len(jobs) and head.get("code") == CODE:
                    while True:
                        try:
                            batch = pickle.load(fh)
                        except EOFError:
                            break
                        for n, o in batch.items():
                            out[n] = o
                            done.add(n)
        except Exception as e:  # noqa: BLE001  (a batch cut short by a crash: keep what loaded)
            print(f"checkpoint read stopped: {e!r}", flush=True)
        if done:
            print(f"resuming: {len(done)} of {len(jobs)} burns from {CKPT}", flush=True)
    if not done:
        with open(CKPT, "wb") as fh:
            pickle.dump({"n": len(jobs), "code": CODE}, fh)
    fresh = []

    def save():
        if fresh:
            with open(CKPT, "ab") as fh:
                pickle.dump({n: out[n] for n in fresh}, fh)
            fresh.clear()

    t0 = time.time()
    failed = sum(out[n] is None for n in done)
    pool = Pool(min(POOL, workers()), initializer=init)
    try:
        # imap_unordered streams results with no polling: an earlier loop that scanned every
        # pending result held the GIL and starved the pool's feeder threads, so workers sat at
        # 0.2 core each and the build ran ten times slower (2026-11-29). next(timeout) catches a
        # result that never comes (a worker that died: Pool otherwise waits forever).
        todo = [(n, jobs[n]) for n in range(len(jobs)) if n not in done]
        it = pool.imap_unordered(_indexed, todo, chunksize=1)
        got = set()
        for _ in range(len(todo)):
            try:
                n, o = it.next(timeout=LOST_AFTER)
            except multiprocessing.TimeoutError:
                lost = [n for n, _ in todo if n not in got]
                print(f"{len(lost)} burns never came back (a worker died?): counted as failed", flush=True)
                for n in lost:
                    out[n] = None
                    done.add(n)
                    fresh.append(n)
                    failed += 1
                break
            got.add(n)
            out[n] = o
            done.add(n)
            fresh.append(n)
            failed += o is None
            if len(done) % 500 == 0:
                print(f"{len(done)}/{len(jobs)} burns in {time.time() - t0:.0f} s; {failed} failed or timed out",
                      flush=True)
            if len(done) % 200 == 0:
                save()
    finally:
        pool.terminate()
    save()
    print(f"{len(done)}/{len(jobs)} burns in {time.time() - t0:.0f} s; {failed} failed or timed out", flush=True)
    return out


def main():
    from gen_data import workers
    if sys.argv[1:] == ["time"]:
        init()
        for t9 in (1.0, 2.5, 6.0):
            for c0 in (0.1, 0.5):
                t0 = time.time()
                r = one((8.0, t9, c0))
                print(f"T9 {t9} c0 {c0}: {time.time() - t0:.1f} s, carbon levels {np.isfinite(r[0]).sum()}, "
                      f"oxygen levels {0 if r[2] is None else np.isfinite(r[2]).sum()}", flush=True)
        return
    jobs = [(lr, t9, c0) for lr in LOG_RHO for t9 in T9 for c0 in C0S]
    out = _run(jobs)
    nr, nt, nc, L, M = len(LOG_RHO), len(T9), len(C0S), len(XCL), len(XOL)
    tc, Xc, Tc = np.full((nr, nt, nc, L), np.nan), np.full((nr, nt, nc, L, 13), np.nan), np.full((nr, nt, nc, L), np.nan)
    to, Xo, To = np.full((nr, nt, nc, M), np.nan), np.full((nr, nt, nc, M, 13), np.nan), np.full((nr, nt, nc, M), np.nan)
    Xpo, Tpo = np.full((nr, nt, nc, len(TAU), 13), np.nan), np.full((nr, nt, nc, len(TAU)), np.nan)
    Xpc, Tpc = np.full((nr, nt, nc, len(TAU), 13), np.nan), np.full((nr, nt, nc, len(TAU)), np.nan)
    for n, o in enumerate(out):
        if o is None:
            continue
        i, rest = divmod(n, nt * nc)
        j, c = divmod(rest, nc)
        tc[i, j, c], Xc[i, j, c], Tc[i, j, c] = o[0], o[1][:, :13], o[1][:, 13]
        if o[2] is not None:
            to[i, j, c], Xo[i, j, c], To[i, j, c] = o[2], o[3][:, :13], o[3][:, 13]
        if o[4] is not None:
            Xpo[i, j, c], Tpo[i, j, c] = o[4][:, :13], o[4][:, 13]
        if o[5] is not None:
            Xpc[i, j, c], Tpc[i, j, c] = o[5][:, :13], o[5][:, 13]
    np.savez_compressed("qsestages.npz", log_rho=LOG_RHO, T9=T9, c0=C0S, xcl=XCL, xol=XOL, tc=tc, Xc=Xc, Tc=Tc,
                        to=to, Xo=Xo, To=To, tau=TAU, Xpo=Xpo, Tpo=Tpo, Xpc=Xpc, Tpc=Tpc, c_off=C_OFF, o_off=O_OFF, t_max=T_MAX)
    if os.path.exists(CKPT):
        os.remove(CKPT)
    print(f"qsestages.npz (self-heated): {sum(o is not None for o in out)} of {len(out)} burns; "
          f"oxygen paths {np.isfinite(to).any(axis=-1).sum()} of {nr * nt * nc}; continued {np.isfinite(Xpo).all(axis=(-1, -2)).sum()}; "
          f"after-carbon samples {np.isfinite(Xpc).all(axis=(-1, -2)).sum()}")


if __name__ == "__main__":
    main()
