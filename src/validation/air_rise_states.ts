// The starting states of the tests of the air's vertical motion (air_rise.ts, tests/unit/air_rise.test.ts), and the linear
// solution of one: on planets a few tens of kilometers across, where the air rises as fast as it blows.
import { airLevels, airUnits, meanExner, type AirPlanet, type AirSpec } from '../sphere/air';

const [G, R, CP] = [9.80616, 287, 1004.5];
export const small = (radius: number): AirPlanet => ({ radius, omega: 0, g: G, R, cp: CP });

/** Legendre's polynomial of degree 4: a pattern on the sphere that a small wave keeps. */
export const P4 = (z: number) => (35 * z ** 4 - 30 * z * z + 3) / 8;
const [T0, WIDE] = [250, 1500];
/** How high the wave starts, m, and the scale height of its air. */
export const ZC = 5000;
export const HS = (R * T0) / G;
const bump = (z: number) => Math.exp(-(((z - ZC) / WIDE) ** 2));

/** Air at rest of one temperature, warmer by up to `amp` K in the pattern P4 around 5 km up. */
export function waveAir(layers: number, radius: number, amp: number, vertical: boolean): AirSpec {
  const u = airUnits(small(radius), T0);
  const s = airLevels(layers);
  const parts = 20;
  const heat = Array.from({ length: layers }, (_, k) => {
    let b = 0;
    for (let i = 0; i < parts; i++) b += bump(-HS * Math.log(s[k] + ((i + 0.5) / parts) * (s[k + 1] - s[k]))) / parts;
    return [T0, amp * b].map((t) => (u.cp * t) / meanExner(s[k], s[k + 1], u.kappa));
  });
  return { ...u, layers, vertical, init: { sample: (_x, _y, z, out) => { for (let k = 0; k < layers; k++) out.set([s[k + 1] - s[k], 0, 0, 0, (s[k + 1] - s[k]) * (heat[k][0] + P4(z) * heat[k][1])], 5 * k); } } };
}

/** The speed up (m/s) 5 km above the crest of that wave at `times` (s), by the linear equations in one column 100 km high (sound from a lid at 50 km was back by 420 s), 50 m by 50 m. */
export function waveSpeeds(radius: number, amp: number, times: readonly number[]): number[] {
  const [M, dz, dt] = [2000, 50, 0.05];
  const k2 = 20 / radius ** 2;
  const gamma = CP / (CP - R);
  const rho = (z: number) => (1e5 / (R * T0)) * Math.exp(-z / HS);
  const [chi, p, r, w] = [new Float64Array(M), new Float64Array(M), new Float64Array(M), new Float64Array(M + 1)];
  const mid = Float64Array.from({ length: M }, (_, i) => rho((i + 0.5) * dz));
  const face = Float64Array.from({ length: M + 1 }, (_, i) => rho(i * dz));
  let phi = 0;
  for (let i = 0; i < M; i++) {
    const b = (G * amp * bump((i + 0.5) * dz) * dz) / T0;
    p[i] = mid[i] * (phi + 0.5 * b);
    r[i] = p[i] / (R * T0) - (mid[i] * amp * bump((i + 0.5) * dz)) / T0;
    phi += b;
  }
  const out: number[] = [];
  for (let s = 0; out.length < times.length; s++) {
    if (s === Math.round(times[out.length] / dt)) out.push(w[ZC / dz]);
    for (let i = 0; i < M; i++) chi[i] -= (dt * p[i]) / mid[i];
    for (let i = 1; i < M; i++) w[i] -= (dt * ((p[i] - p[i - 1]) / dz + 0.5 * G * (r[i] + r[i - 1]))) / face[i];
    for (let i = 0; i < M; i++) {
      const spread = -k2 * chi[i] + (w[i + 1] - w[i]) / dz;
      const up = 0.5 * (w[i] + w[i + 1]);
      p[i] += dt * mid[i] * (G * up - gamma * R * T0 * spread);
      r[i] += dt * mid[i] * (up / HS - spread);
    }
  }
  return out;
}

/** Air stirred through (one potential temperature, 300 K) with a bubble up to 2 K warmer, 2 km in radius and 2 km up over the north pole (after Bryan & Fritsch 2002), over a hill if asked. */
export function bubbleAir(layers: number, radius: number, hill = 0): AirSpec {
  const u = airUnits(small(radius), 300);
  const s = airLevels(layers);
  const height = (p: number) => ((CP * 300) / G) * (1 - p ** u.kappa);
  return {
    ...u, layers, vertical: true,
    init: {
      ground: hill ? (x, y, z) => u.gravity * hill * Math.exp(-20 * ((x - 0.4) ** 2 + (y - 0.2) ** 2 + (z - 0.9) ** 2)) : undefined,
      sample: (x, y, z, out) => {
        const far = radius * Math.atan2(Math.hypot(x, y), z);
        const h0 = hill * Math.exp(-20 * ((x - 0.4) ** 2 + (y - 0.2) ** 2 + (z - 0.9) ** 2));
        const ps = (1 - (G * h0) / (CP * 300)) ** (1 / u.kappa);
        for (let k = 0; k < layers; k++) {
          let warm = 0;
          for (let i = 0; i < 8; i++) {
            const l = Math.hypot(far, height(ps * (s[k] + ((i + 0.5) / 8) * (s[k + 1] - s[k]))) - 2000) / 2000;
            if (l < 1) warm += 0.25 * Math.cos(0.5 * Math.PI * l) ** 2;
          }
          const d = ps * (s[k + 1] - s[k]);
          out.set([d, 0, 0, 0, d * u.cp * (300 + warm)], 5 * k);
        }
      },
    },
  };
}
