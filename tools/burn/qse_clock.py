"""Is the silicon-burning clock universal at fixed (rho, T)? Constant-T burns from C/O and from the
self-heated reference's ash (case 1 at 1e-4 s), timed from when C+O < 0.02, against q progress."""
import numpy as np
from scipy.integrate import solve_ivp

import burner
import train
from nse import _rhs_const_t, A, net_equilibrium

q = train.nuclear_q()
rho, T = 1e7, 4.8e9
X0 = np.zeros(13); X0[1] = X0[2] = 0.5
Xash, Tash, _ = burner.burn(X0, rho, 3.5e9, 1e-4)
print("ash at 1e-4:", np.round(Xash, 3), "T9", Tash / 1e9)
qe = net_equilibrium(rho, T) @ q
ts = np.concatenate([[0], np.logspace(-9, 1, 800)])
for name, Xs in [("C/O", X0), ("ash", Xash)]:
    s = solve_ivp(_rhs_const_t, (0, 10), Xs / A, method="BDF", args=(rho, T), rtol=1e-8, atol=1e-14, t_eval=ts)
    X = (np.maximum(s.y, 0) * A[:, None]).T
    X /= X.sum(1, keepdims=True)
    co = X[:, 1] + X[:, 2]
    k0 = int(np.argmax(co < 0.02))
    qs = X @ q
    p = (qs - qs[k0]) / (qe - qs[k0])
    out = []
    for lvl in (0.1, 0.3, 0.5, 0.7, 0.9, 0.99):
        k = int(np.argmax(p >= lvl))
        out.append(f"p{lvl}: t {ts[k] - ts[k0]:.1e} Ni {X[k, 12]:.2f} He {X[k, 0]:.4f}")
    print(f"{name}: t0 {ts[k0]:.1e} q0 {qs[k0]:.3e} qe {qe:.3e} | " + "; ".join(out))
