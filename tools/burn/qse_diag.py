"""Where does the hybrid's case-1 bias come from? Reference vs hybrid T and X over time."""
import numpy as np
import burner
import train
from score import Half
import qse_proto as qp

m = train.load_model("model_dagger_36a.pt")
m.net = Half(m.net)
X0 = np.zeros(13); X0[1] = X0[2] = 0.5
rho, T0 = 1e7, 3.5e9
times = np.array([1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1])
Xr, Tr, _ = burner.burn(X0, rho, T0, 0.1, t_eval=times)
names = burner.NAMES
dt = 1e-5
X, T = X0[None].copy(), np.array([T0])
t = 0.0
k = 0
for tt in times:
    n = int(round((tt - t) / dt))
    X, T = qp.hybrid_roll(m, [rho], X, T, dt, n)
    t = tt
    w, ok = qp._corners(np.log10([rho]), T / 1e9)
    q0, qe = qp._lerp("g0", w), qp._lerp("ge", w)
    p = (X[:, qp.FE].sum(1) - q0) / (qe - q0)
    print(f"t={tt:.0e}  ref T9 {Tr[k]/1e9:.3f} Si {Xr[5,k]:.2f} Ni {Xr[12,k]:.2f} He {Xr[0,k]:.3f} O {Xr[2,k]:.3f} | "
          f"hyb T9 {T[0]/1e9:.3f} Si {X[0,5]:.2f} Ni {X[0,12]:.2f} He {X[0,0]:.3f} O {X[0,2]:.3f} p {p[0]:.2f} ok {ok[0]}", flush=True)
    k += 1
# the path's equilibrium at the reference's final T
w, _ = qp._corners(np.log10([rho]), np.array([Tr[-1] / 1e9]))
print("table Xeq Ni at ref final T:", qp._lerp("Xeq", w)[0, 12])
