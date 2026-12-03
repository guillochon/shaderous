"""
Writes tests/unit/fixtures/comoving_waves.json: values of the linear-wave solutions of Berlok (2022)
(https://github.com/tberlok/comoving_mhd_waves) that tests/unit/comoving_waves.test.ts holds the
float64 reference src/reference/comoving_waves.ts to. Berlok's right-hand side and closed forms are
transcribed here in his variables (H0 = 1, k = 2 pi, a from ai = 1/128 to 1; the repository states no
license, so numbers and equations are kept, not code), and integrated with scipy's BDF as his
scipy classes do (atol 1e-10, rtol 1e-8): an integrator of another family than the reference's RK4.
His own code was not run here (the equations were read from his repository and transcribed).

    python -I tools/comoving/berlok_fixture.py tests/unit/fixtures/comoving_waves.json

(needs numpy and scipy).
"""
import json, sys
import numpy as np
from scipy.integrate import solve_ivp

ai = 1 / 128
k = 2 * np.pi
a = np.logspace(np.log10(ai), 0, 13)
z = lambda c: [[float(np.real(x)), float(np.imag(x))] for x in np.atleast_1d(c)]


def adot(x):  # Einstein-de Sitter, H0 = 1
    return x * np.sqrt(1 / x**3)


def magnetosonic_scipy(gamma, Vs, Va, Vg, A_u, A_rho):
    def rhs(x, y):
        return [-1j * k / (x**2 * adot(x)) * y[1],
                -1j * k / adot(x) * (Vs**2 / x**(3 * (gamma - 1)) + (Va**2 - Vg**2) / x) * y[0]]
    s = solve_ivp(rhs, [ai, 1], np.array([A_rho, ai * A_u * Vs], dtype=complex), method='BDF', dense_output=True, atol=1e-10, rtol=1e-8)
    y = s.sol(a)
    return y[0], y[1] / a / Vs


def magnetosonic_43(Vs, Va, Vg, A_u, A_rho):
    OS, OA, OG = k * Vs, k * Va, k * Vg
    kap = np.sqrt(OS**2 + OA**2 - OG**2 - 1 / 16 + 0j)
    L = np.log(a / ai)
    if kap == 0:
        d = (a / ai)**-0.25 * (A_rho + (A_rho - 4j * OS * np.sqrt(ai) * A_u) / 4 * L)
        u = (a / ai)**-0.75 * (A_u - (A_u / 4 + 1j * A_rho / (16 * np.sqrt(ai) * OS)) * L)
    else:
        psi = kap * L
        d = (a / ai)**-0.25 * (A_rho * np.cos(psi) + (A_rho - 4j * OS * np.sqrt(ai) * A_u) / (4 * kap) * np.sin(psi))
        u = (a / ai)**-0.75 * (A_u * np.cos(psi) - (A_u / (4 * kap) + 1j * A_rho * (1 + 16 * kap**2) / (16 * np.sqrt(ai) * kap * OS)) * np.sin(psi))
    return d, u


def alfven_scipy(OmegaA, A_u, A_B, Gamma):
    def rhs(x, y):
        return [1j * OmegaA / (x**2 * adot(x)) * y[1],
                1j * OmegaA / (x * adot(x)) * y[0] - Gamma * x**-2.5 * x / adot(x) * y[1]]
    s = solve_ivp(rhs, [ai, 1], np.array([A_B, ai * A_u], dtype=complex), method='BDF', dense_output=True, atol=1e-10, rtol=1e-8)
    y = s.sol(a)
    return y[0], y[1] / a


def alfven_closed(OmegaA, A_u, A_B, Gamma):
    kap = np.sqrt(OmegaA**2 - (1 + 2 * Gamma)**2 / 16 + 0j)
    L = np.log(a / ai)
    g = 1 + 2 * Gamma
    if kap == 0:
        d = (a / ai)**-0.25 * (A_B + g * (A_B + 1j * np.sqrt(ai) * A_u) / 4 * L)
        u = (a / ai)**-0.75 * (A_u + g * (-A_u + 1j / np.sqrt(ai) * A_B) / 4 * L)
    else:
        psi = kap * L
        d = (a / ai)**-0.25 * (A_B * np.cos(psi) + (A_B * g + 4j * OmegaA * np.sqrt(ai) * A_u) / (4 * kap) * np.sin(psi))
        u = (a / ai)**-0.75 * (A_u * np.cos(psi) - (A_u * g - 4j * OmegaA / np.sqrt(ai) * A_B) / (4 * kap) * np.sin(psi))
    return d * (a / ai)**(-Gamma / 2), u * (a / ai)**(-Gamma / 2)


cases = []
for gamma, Vs, Va, Vg, how in [
    (4 / 3, 1 / 5, 0, 0, 'closed'), (4 / 3, 1 / 5, 0, 1 / 4, 'closed'), (4 / 3, 1 / 5, 1 / 2, 1 / 4, 'closed'),
    (4 / 3, 1 / 4 / k, 0, 0, 'closed'),  # kappa = 0
    (4 / 3, 0.02, 0, 0.2, 'closed'),  # growing (kappa imaginary)
    (5 / 3, 1 / 10, 0, 0, 'scipy'), (5 / 3, 1 / 10, 1 / 2, 1 / 4, 'scipy'), (5 / 3, 1 / 20, 0, 1 / 4, 'scipy'),
    (1.2, 1 / 2, 0, 1 / 4, 'scipy'), (1.2, 1 / 2, 1 / 8, 0, 'scipy'),
]:
    d, u = (magnetosonic_43(Vs, Va, Vg, 1.0, 0.2) if how == 'closed' else magnetosonic_scipy(gamma, Vs, Va, Vg, 1.0, 0.2))
    cases.append(dict(kind='magnetosonic', how=how, k=k, gamma=gamma, Vs=Vs, Va=Va, Vg=Vg, ai=ai, A_u=1.0, A_rho=0.2, a=list(a), delta=z(d), u=z(u)))

# Alfven waves. His sign: d(dB)/da = +i Omega ... a du, the opposite of the compressible waves' du.
for Gamma, Os in [(0.0, [1 / 16, 1 / 4, 1.0, np.pi]), (0.25, [1 / 16, 0.375, np.pi])]:
    for OmegaA in Os:
        for how, f in (('closed', alfven_closed), ('scipy', alfven_scipy)):
            if how == 'scipy' and OmegaA not in (np.pi, 1 / 16):
                continue
            d, u = f(OmegaA, 1.0, float(np.sqrt(ai)), Gamma)
            cases.append(dict(kind='alfven', how=how, OmegaA=OmegaA, ai=ai, A_u=1.0, A_B=float(np.sqrt(ai)), Gamma=Gamma, a=list(a), delta=z(d), u=z(u)))

json.dump(dict(source='Berlok (2022), github.com/tberlok/comoving_mhd_waves, equations transcribed', cases=cases), open(sys.argv[1], 'w'))
print(len(cases), 'cases')
