"""Phase points for tests/unit/aneos_dome.test.ts: ANEOS's own vapor dome (its Maxwell
construction, as the TWO-PHASE BOUNDARIES of ANEOS.OUTPUT print it), per material, from
pyaneos with NOTENSION as tools/eos/aneos_table.py runs it. For each: the critical point and
the dome's boundary at its temperatures, in g/cm^3, K and dyn/cm^2. The pressure is the
vapor's: the condensed side's, recomputed at its density, has stray rows (Fe85Si15 near 2300 K
is ten times off), where the vapor's is smooth.

    python tools/eos/aneos_dome.py <pyaneos checkout> <name>=<dir with ANEOS.INPUT> ...

Writes tests/unit/aneos_dome.json.
"""
import json
import sys
from pathlib import Path

import aneos_table as at

out = {}
for spec in sys.argv[2:]:
    name, deck = spec.split("=", 1)
    m = at.load_material(Path(sys.argv[1]), deck)
    from pyaneos import output as po  # on the path once load_material has run

    nt = m.as_nt()
    # Internal units: K = eV * TCONV, g/cm^3, dyn/cm^2 (PCONV is to GPa).
    tc, rc = float(m.tct), float(m.rsol[0])
    pc = po._phase_point(nt, tc, rc, 0.0)[0]
    rows = []
    for k in range(len(m.ttwo)):
        t, rl, rv = float(m.ttwo[k]), float(m.rsol[k]), float(m.rvap[k])
        if t <= 0 or rv <= 0:
            continue
        p = po._vapor_point(nt, t, rv, m.dpdtm)[0]
        rows.append([float(f"{t * po.TCONV:.7g}"), float(f"{rl:.7g}"), float(f"{rv:.7g}"), float(f"{p:.7g}")])
    out[name] = {
        "critical": {"T": float(f"{tc * po.TCONV:.7g}"), "rho": float(f"{rc:.7g}"), "p": float(f"{pc:.7g}")},
        "dome": rows,
    }
    print(name, out[name]["critical"], len(rows), "rows")
Path(__file__).parents[2].joinpath("tests/unit/aneos_dome.json").write_text(json.dumps(out) + "\n")
