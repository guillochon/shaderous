"""The shipped equation-of-state table (src/eos/helmholtz_table.bin, made by make_table.py) for
the burner and its training: the same bicubic Hermite interpolation as eos/helmholtz.wgsl and
src/eos/helmholtz.ts (the lookup itself is table.py, as theirs is eos/table.wgsl and table.ts), in numpy (thermo, for burner.py's heat capacity) and in torch (thermo_t
and heat_t, batched and differentiable, for train.py's rollouts). Ye = 1/2, as for every
nucleus of the alpha chain.

All per unit mass, cgs: e is the thermal energy per gram above the zero-temperature electrons.

The ions' Coulomb energy is included as the simulator has it by default (src/eos/helmholtz.ts,
eos/helmholtz.wgsl, multiplier 1): its thermal part in thermo / thermo_t, its cold part (which
does not depend on T but does on the composition) in cold / cold_t, both faded out in thin matter.
The simulator holds the total energy, thermal plus cold, so a step that changes the ions changes
the cold part and the heat with it (heat_t, energy_t). HELM_COULOMB=0 drops them (the burner's
training data before 2026-12-01 had none).
"""
import json
import math
import os
import re
from pathlib import Path

import numpy as np

from table import basis as _basis, basis1 as _basis1, basis2 as _basis2, comb as _comb

ROOT = Path(__file__).resolve().parents[2]
_meta_src = (ROOT / "src" / "eos" / "helmholtz_meta.ts").read_text(encoding="utf-8")
META = json.loads(re.search(r"HELM_META = (\{.*\}) as const", _meta_src, re.S).group(1))
TAB = np.fromfile(ROOT / "src" / "eos" / "helmholtz_table.bin", dtype="<f4").astype(np.float64).reshape(META["rows"], META["width"], 4)
K, MU, MEC2, ARAD = (META["consts"][k] for k in ("k", "mu", "mec2", "arad"))
NQ = 2 * math.pi * META["consts"]["me"] * K / META["consts"]["h"] ** 2
L10 = math.log(10.0)
YE = 0.5
LNT_MIN, LNT_MAX = math.log(1e4), math.log(1e11)
_T, _P = META["table"], META["pair"]
_Q, _DQ, _D2Q = (np.array(_P[k]) for k in ("q", "dq", "d2q"))

# ---- The ions' Coulomb energy (src/eos/helmholtz.ts has the derivation; the same fits and fade) ----
COULOMB = float(os.environ.get("HELM_COULOMB", "1"))
CA1, CB1, CC1, CD1 = -0.898004, 0.96786, 0.220703, -0.86097
CA2, CB2, CC2 = 0.29561, 1.9885, 0.288675
CK = -CA1 - 2 * CC2 + CA2 / CB2 - 4 * CB1 + 4 * CC1     # f_th continuous at Gamma = 1
E2 = 2.30707751e-19
GAMMA_T = (E2 / K) * (4 * math.pi / (3 * MU)) ** (1 / 3)
_me, _h = META["consts"]["me"], META["consts"]["h"]
_c = math.sqrt(MEC2 / _me)
_aDeg = math.pi * _me**4 * _c**5 / (3 * _h**3)
_rhoD = MU * 8 * math.pi / 3 * (_me * _c / _h) ** 3
FADE = 64 * ((-CA1 / 3) * E2 * (4 * math.pi / 3) ** (1 / 3) * MU ** (-4 / 3) / (_aDeg * 1.6 * _rhoD ** (-5 / 3))) ** 3


def _cfns(G, xp=np):
    """The thermal Coulomb functions at coupling G: (f_th, g = G f_th', G g'), either branch."""
    Gs = np.maximum(G, 1e-30) if xp is np else G.clamp_min(1e-30)
    q = xp.sqrt(xp.sqrt(Gs))
    hi = (4 * CB1 * q - 4 * CC1 / q + CD1 * xp.log(Gs) + CK, CB1 * q + CC1 / q + CD1, 0.25 * (CB1 * q - CC1 / q))
    s3 = Gs * xp.sqrt(Gs)
    y = Gs**CB2
    lo = (-CA1 * Gs - 2 * CC2 * s3 + CA2 / CB2 * y, -CA1 * Gs - 3 * CC2 * s3 + CA2 * y, -CA1 * Gs - 4.5 * CC2 * s3 + CA2 * CB2 * y)
    return tuple(xp.where(G >= 1, a, b) for a, b in zip(hi, lo))


def _cscale(rho, ia, xp=np):
    """The fade w, the cold Coulomb energy per gram before it (erg/g, negative), Gamma T."""
    z = YE / ia
    r = rho * YE / (FADE * z * z)
    gT = GAMMA_T * z * z * (rho * ia) ** (1 / 3)
    return r / (1 + r), CA1 * ia * K / MU * gT, gT


def _coul_thermal(rho, lnT, ia, xp=np):
    """(e, de/dln T) of the thermal Coulomb part, per gram."""
    if COULOMB == 0:
        return 0.0, 0.0
    w, _, gT = _cscale(rho, ia, xp)
    T = xp.exp(lnT)
    _, g, gp = _cfns(gT / T, xp)
    s = COULOMB * w * ia * K * T / MU
    return s * g, s * (g - gp)


def cold(rho, ia):
    """numpy: the cold Coulomb energy per gram (erg/g, negative), as helmCoulombCold's e."""
    if COULOMB == 0:
        return 0.0 * np.asarray(rho, float)
    w, e0, _ = _cscale(np.asarray(rho, float), np.asarray(ia, float))
    return COULOMB * w * e0


def _cheb(c, x):
    b1 = b2 = 0.0 * x
    for k in range(len(c) - 1, 0, -1):
        b1, b2 = 2 * x * b1 - b2 + c[k], b1
    return x * b1 - b2 + c[0]


def thermo(rho, lnT, ia):
    """numpy: (e, de/dln T) per gram at density rho, ln T, ions per atomic mass unit ia (1/Abar)."""
    rho, lnT, ia = np.broadcast_arrays(np.asarray(rho, float), np.asarray(lnT, float), np.asarray(ia, float))
    lt = lnT / L10
    x = np.clip((np.log10(rho * YE) - _T["r0"]) / _T["d"], 0, _T["nr"] - 1.0001)
    y = np.clip((lt - _T["t0"]) / _T["d"], 0, _T["nt"] - 1.0001)
    i, j = x.astype(int), y.astype(int)
    u, v = x - i, y - j
    nodes = [TAB[i + a, j + b] for a in (0, 1) for b in (0, 1)]
    sc = 1.0 / (_T["d"] * L10)
    ht = _comb(nodes, _basis(u), _basis1(v)) * sc
    htt = _comb(nodes, _basis(u), _basis2(v)) * sc * sc
    T = np.exp(lnT)
    beta = K * T / MEC2
    px = np.clip((lt - _P["mid"]) / _P["half"], -1, 1)
    ps = 1.0 / (_P["half"] * L10)
    pp = np.exp(np.log(4 * K / rho) + lnT + 1.5 * np.log(NQ * T) - 1 / beta + _cheb(_Q, px))
    l1 = 2.5 + 1 / beta + _cheb(_DQ, px) * ps
    l2 = -1 / beta + _cheb(_D2Q, px) * ps * ps
    sm = YE * K * T / MU
    im = ia * K * T / MU
    rm = ARAD * T**4 / rho
    ce, cde = _coul_thermal(rho, lnT, ia)
    e = pp * (l1 - 1) - sm * ht + 1.5 * im + rm + ce
    de = pp * (l1 * l1 - l1 + l2) - sm * (ht + htt) + 1.5 * im + 4 * rm + cde
    return e, de


def energy(rho, lnT, ia):
    """numpy: the thermal energy plus the cold Coulomb energy per gram, the part of the
    simulator's total energy that burning moves at fixed density."""
    return thermo(rho, lnT, ia)[0] + cold(rho, ia)


def ions(X, A):
    """Ions per atomic mass unit of mass fractions X (last axis) with nucleon numbers A."""
    return (np.asarray(X) / np.asarray(A)).sum(axis=-1)


# ---- torch ----

_tt = {}


def _torch_consts(torch, device, dtype):
    key = (str(device), dtype)
    if key not in _tt:
        _tt[key] = (torch.tensor(TAB, device=device, dtype=dtype),
                    torch.tensor(np.stack([_Q, _DQ, _D2Q], axis=1), device=device, dtype=dtype))
    return _tt[key]


def _cheb_t(torch, C, x):
    """Several Chebyshev series (columns of C) at x at once: T_k(x) by the recurrence, then
    one matrix product. Fewer kernel launches than three Clenshaw sums."""
    Tk = [torch.ones_like(x), x]
    for _ in range(2, C.shape[0]):
        Tk.append(2 * x * Tk[-1] - Tk[-2])
    return torch.stack(Tk, dim=-1) @ C


def thermo_t(rho, lnT, ia):
    """torch, batched and differentiable: (e, de/dln T) per gram, as thermo."""
    import torch
    tab, C = _torch_consts(torch, lnT.device, lnT.dtype)
    lt = lnT / L10
    x = ((torch.log10(rho * YE) - _T["r0"]) / _T["d"]).clamp(0, _T["nr"] - 1.0001)
    y = ((lt - _T["t0"]) / _T["d"]).clamp(0, _T["nt"] - 1.0001)
    i, j = x.detach().floor().long(), y.detach().floor().long()
    u, v = x - i, y - j
    nodes = [tab[i + a, j + b] for a in (0, 1) for b in (0, 1)]
    sc = 1.0 / (_T["d"] * L10)
    ht = _comb(nodes, _basis(u), _basis1(v)) * sc
    htt = _comb(nodes, _basis(u), _basis2(v)) * sc * sc
    T = torch.exp(lnT)
    beta = K * T / MEC2
    px = ((lt - _P["mid"]) / _P["half"]).clamp(-1, 1)
    ps = 1.0 / (_P["half"] * L10)
    q = _cheb_t(torch, C, px)
    pp = torch.exp(torch.log(4 * K / rho) + lnT + 1.5 * torch.log(NQ * T) - 1 / beta + q[..., 0])
    l1 = 2.5 + 1 / beta + q[..., 1] * ps
    l2 = -1 / beta + q[..., 2] * ps * ps
    sm = YE * K * T / MU
    im = ia * K * T / MU
    rm = ARAD * T**4 / rho
    ce, cde = _coul_thermal(rho, lnT, ia, torch)
    e = pp * (l1 - 1) - sm * ht + 1.5 * im + rm + ce
    de = pp * (l1 * l1 - l1 + l2) - sm * (ht + htt) + 1.5 * im + 4 * rm + cde
    return e, de


def cold_t(rho, ia):
    """torch: the cold Coulomb energy per gram, as cold."""
    import torch
    if COULOMB == 0:
        return torch.zeros_like(rho)
    w, e0, _ = _cscale(rho, ia, torch)
    return COULOMB * w * e0


def energy_t(rho, lnT, ia):
    """torch: (thermal plus cold energy, its slope in ln T), as energy."""
    e, de = thermo_t(rho, lnT, ia)
    return e + cold_t(rho, ia), de


def heat_t(rho, T0, ia0, ia1, de_released, iters=6):
    """torch: the temperature after a step that released de_released (erg/g) at density rho and
    changed the ions per amu from ia0 to ia1, as Shaderous has it: the energy added to the
    gas's total, and T read back with the new composition, e(rho, T1, ia1) + e_cold(rho, ia1)
    = e(rho, T0, ia0) + e_cold(rho, ia0) + de.
    Newton in ln T from T0, in double precision, differentiable throughout."""
    import torch
    dt = rho.dtype
    r, ln0 = rho.double(), torch.log(T0.double().clamp(1e4, 1e11))
    goal = energy_t(r, ln0, ia0.double())[0] + de_released.double()
    lnT = ln0
    for _ in range(iters):
        e, de = energy_t(r, lnT, ia1.double())
        lnT = (lnT - ((e - goal) / de).clamp(-1.0, 1.0)).clamp(LNT_MIN, LNT_MAX)
    return torch.exp(lnT).to(dt)
