"""Principal Hugoniots for tests/unit/aneos_hugoniot.test.ts: ANEOS itself (pyaneos, with
NOTENSION, as tools/eos/aneos_table.py runs it), from each material's state at 298 K and the
density its published Hugoniot starts from, at compressions rho / rho0 from 1.05 up. For each
density, the temperature at which the Rankine-Hugoniot energy condition
    e - e0 = (p + p0) (1 / rho0 - 1 / rho) / 2
holds, found by bisection in ln T; then the pressure, the particle velocity
up = sqrt((p - p0) (1 / rho0 - 1 / rho)) and the shock velocity us = up / (1 - rho0 / rho).
Rows are [rho (g/cm^3), T (K), p (dyn/cm^2), up (cm/s), us (cm/s)].

    python tools/eos/aneos_hugoniot.py <pyaneos checkout> <name>=<dir with ANEOS.INPUT> ...

Writes tests/unit/aneos_hugoniot.json.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

import aneos_table as at

# The initial density of each material's Hugoniot (g/cm^3), at 298 K: the decks' RHUG where they
# give one (pyrolite's is its glass, 2.94, in tension in ANEOS: the solid's reference density
# 3.35 is used instead, as its NEW-SESAME-HUG.TXT does), else the reference solid's.
RHO0 = {"pyrolite": 3.35, "fe85si15": 7.51, "water": 1.0, "forsterite": 3.22}
T0 = 298.0
# Compressions, up to what each reaches below the tables' 1e6 K (iron's to 2: 15 g/cm^3).
ETA = {"pyrolite": 2.6, "fe85si15": 2.0, "water": 3.4, "forsterite": 2.6}


def state(m, rho, T):
    f = at.evaluate(m, np.array([rho]), np.array([T]))
    return float(f["p"].ravel()[0]), float(f["e"].ravel()[0])


out = {}
for spec in sys.argv[2:]:
    name, deck = spec.split("=", 1)
    m = at.load_material(Path(sys.argv[1]), deck)
    r0 = RHO0[name]
    p0, e0 = state(m, r0, T0)
    rows = []
    for eta in np.arange(1.05, ETA[name] + 1e-9, 0.05):
        rho = r0 * eta
        dv = 1 / r0 - 1 / rho

        def g(lt):
            p, e = state(m, rho, math.exp(lt))
            return e - e0 - 0.5 * (p + p0) * dv

        # The coldest temperature at which the shocked state has at least the energy the jump
        # gives it is the Hugoniot's (on a cold, stiff solid g < 0 at T0 only above some compression).
        lo, hi = math.log(T0 * 0.5), math.log(1e6)
        if g(lo) > 0 or g(hi) < 0:
            continue
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if g(mid) > 0:
                hi = mid
            else:
                lo = mid
        T = math.exp(0.5 * (lo + hi))
        p, _ = state(m, rho, T)
        up = math.sqrt(max(p - p0, 0) * dv)
        us = up / (1 - r0 / rho)
        rows.append([round(rho, 6), float(f"{T:.7g}"), float(f"{p:.7g}"), float(f"{up:.7g}"), float(f"{us:.7g}")])
    out[name] = {"rho0": r0, "T0": T0, "p0": float(f"{p0:.7g}"), "rows": rows}
    print(name, len(rows), "rows; last", rows[-1] if rows else None)
Path(__file__).parents[2].joinpath("tests/unit/aneos_hugoniot.json").write_text(json.dumps(out) + "\n")
