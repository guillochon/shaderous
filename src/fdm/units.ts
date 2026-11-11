// Units of the fuzzy dark matter presets: those of jaxion (github.com/JaxionProject/jaxion,
// jaxion/constants.py). Length in kpc, velocity in km/s, mass in solar masses, so time is in
// kpc / (km/s), about 0.978 Gyr.

/** Gravitational constant, in kpc (km/s)^2 / Msun. */
export const G_KPC = 4.30241002e-6;
/** Reduced Planck constant, in (km/s) kpc Msun. */
export const HBAR = 1.71818134e-87;
/** An electron volt, in Msun (km/s)^2. */
export const EV = 8.05478173e-56;
/** Speed of light, in km/s. */
export const C_KMS = 299792.458;

/** m / hbar for a boson of mass m22 x 1e-22 eV, in 1 / (kpc km/s): 0.0522 for m22 = 1. */
export const mPerHbar = (m22: number): number => (m22 * 1e-22 * EV) / C_KMS ** 2 / HBAR;

/**
 * The timestep of the spectral kick-drift-kick scheme, as jaxion takes it: `safety` (m / hbar)
 * dx^2 / 6, the time in which the fastest wave on the grid turns its phase by about pi / 4.
 */
export const fdmTimestep = (safety: number, m: number, dx: number): number => (safety * m * dx * dx) / 6;
