"""Nuclear statistical equilibrium of the 13 nuclei of the alpha chain, the composition that the
reference network (burner.py) relaxes toward when it is hot.

Every nucleus of the chain has N = Z, so equilibrium has a single unknown, the alpha particle's
chemical potential: a nucleus of A nucleons stands for A/4 alpha particles, mu_i = (A_i/4) mu_a,
and in the Saha form

    n_i = G_i(T) (A_i m_u k T / 2 pi hbar^2)^(3/2) exp(((A_i/4) mu_a - m_i c^2) / kT),

with G_i the ground state's spin degeneracy times the partition function (pynucastro's, as the
reference's reverse rates use) and m_i the network's own masses (aprox13.py), so that this is
the network's own fixed point. sum_i X_i = 1, X_i = n_i A_i m_u / rho, fixes mu_a. No Coulomb
corrections (screening shifts it by a few per cent at 1e8 g/cm^3), Ye = 1/2 exactly.

    from nse import nse; X = nse(rho, T)        # arrays broadcast; X has a last axis of 13
"""
import numpy as np
import pynucastro as pyna

import burner

NAMES = list(burner.NAMES)
A = burner.A
MC2 = burner.net.mass            # rest-mass energy, erg
KB = 1.380649e-16
HBAR = 1.054571817e-27
MU = 1.66053906660e-24
_NUC = [pyna.Nucleus(n.lower()) for n in NAMES]


def ln_g(T):
    """ln of each nucleus's partition function times its spin degeneracy, shape T.shape + (13,)."""
    T = np.asarray(T, dtype=np.float64)
    out = np.empty(T.shape + (13,))
    for i, n in enumerate(_NUC):
        pf = n.partition_function
        lp = np.vectorize(pf.eval)(T) if pf is not None else np.zeros_like(T)
        out[..., i] = np.log(n.spin_states) + lp
    return out


def nse(rho, T, iters=200):
    """Equilibrium mass fractions at density rho (g/cm^3) and temperature T (K), broadcast."""
    rho, T = np.broadcast_arrays(np.asarray(rho, dtype=np.float64), np.asarray(T, dtype=np.float64))
    kT = KB * T
    # ln X_i = c_i + (A_i / 4) v, with v = mu_a / kT - m_a c^2 / kT the one unknown
    q = (A / 4.0) * MC2[0] - MC2                           # energy released making nucleus i from alphas
    c = (ln_g(T) + 1.5 * np.log(A * MU * kT[..., None] / (2 * np.pi * HBAR**2))
         + np.log(A * MU / rho[..., None]) + q / kT[..., None])
    a4 = A / 4.0
    # sum_i exp(c_i + a4_i v) = 1 is monotonic in v: Newton in v on ln(sum), from a bracket guess.
    v = np.min(-c / a4, axis=-1)
    for _ in range(iters):
        z = c + a4 * v[..., None]
        zmax = z.max(axis=-1, keepdims=True)
        w = np.exp(z - zmax)
        s = w.sum(axis=-1)
        f = np.log(s) + zmax[..., 0]                       # ln sum X
        df = (w * a4).sum(axis=-1) / s                     # d f / d v
        step = f / df
        v = v - step
        if np.all(np.abs(step) < 1e-12):
            break
    X = np.exp(c + a4 * v[..., None])
    return X / X.sum(axis=-1, keepdims=True)


def _rhs_const_t(t, Y, rho, T):
    from pynucastro.screening import screen5
    return burner.net.rhs(t, np.maximum(Y, 0.0), rho, T, screen5)


def net_equilibrium(rho, T, X0=None, t_end=1e4):
    """The reference network's own fixed point at density rho and temperature T, held fixed: the
    network integrated (BDF) at constant temperature for t_end seconds, from X0 (default the
    Saha equilibrium above, which it sits near). Screened as the reference is, so this, not
    nse(), is where the reference goes: at 1e9 g/cm^3 and 6.9e9 K it holds Ni56 0.79 where nse()
    gives 0.57."""
    from scipy.integrate import solve_ivp
    X0 = nse(rho, T) if X0 is None else np.asarray(X0, dtype=np.float64)
    sol = solve_ivp(_rhs_const_t, (0.0, t_end), X0 / A, method="BDF", args=(rho, T), rtol=1e-8,
                    atol=1e-14)
    Y = np.maximum(sol.y[:, -1], 0.0)
    X = Y * A
    return X / X.sum()


if __name__ == "__main__":
    for rho in (1e7, 1e8, 1e9):
        for T9 in (4.5, 5.5, 6.5, 8.0):
            X = nse(rho, T9 * 1e9)
            top = sorted(zip(X, NAMES), reverse=True)[:4]
            print(f"rho {rho:.0e} T9 {T9}: " + ", ".join(f"{n} {x:.3f}" for x, n in top))
