// The preview of a layer of fluid on a planet (domain.globe): the wind it starts with and, where
// heating drives it, the depth that the heating pulls it toward. Both are worked out from the
// document alone, a few thousand points of the near side of the sphere, with no GPU work.
import { sampleColormap } from '../../render/transfer';
import type { SetupSpec } from '../../setup/spec';
import { driveGoal, drivePattern, driveTable } from '../../sphere/drive';
import { airLevels, meanExner } from '../../sphere/air';
import { airFlow, airLayers, flowStart, globeFlow, reliefOf } from '../../sphere/flows';
import { terrainHeights } from '../../sphere/terrain';
import { balancedDepth } from '../../sphere/forcing';

/** Pixels across a globe's picture, stretched to the canvas. */
export const GLOBE_PIXELS = 220;
/** The camera's height over the equator, radians: enough to show a pole. */
const TILT = 0.35;

export interface GlobePictures {
  /** the wind the layer starts with, eastward, in m/s, over the picture's pixels: NaN off the globe */
  wind: Float32Array;
  /** its largest size, m/s */
  fastest: number;
  /** the depth that heating pulls the layer toward, in mean depths (null: heating off or even) */
  heat: Float32Array | null;
  /** how far that rises above and falls below the mean */
  contrast: number;
  /** no heating, but mountains: the ground's height, m, stands in `heat`'s place; this is the highest */
  ground?: number;
  /** air in many layers: its temperature near the ground, K, stands in `heat`'s place, with its range; the wind is the one at 250 hPa */
  kelvin?: [number, number];
}

/** The planet's near side, seen from over longitude 0 (where a locked star stands): x east, y up. */
export function globePictures(spec: SetupSpec, size = GLOBE_PIXELS): GlobePictures {
  const air = airLayers(spec.domain!.globe) ? airPictures(spec) : null;
  const { init, units, forcing } = globeFlow(spec.domain!.globe!);
  const wind = new Float32Array(size * size).fill(NaN);
  const heated = !!air || forcing.heat !== 'none' && forcing.heat !== 'even' && forcing.contrast !== 0;
  const chosen = { ...flowStart(spec.domain!.globe!), ...spec.domain!.globe! };
  const land = heated ? null : terrainHeights(chosen.terrain, reliefOf(chosen));
  let highest = 0;
  const heat = heated || land ? new Float32Array(size * size).fill(NaN) : null;
  let fastest = 0;
  const kelvin: [number, number] = [Infinity, -Infinity];
  const c = Math.cos(TILT);
  const s = Math.sin(TILT);
  const over = chosen.flow === 'atlantic' ? (chosen.stormLon! * Math.PI) / 180 : chosen.flow === 'forecast' ? (chosen.zoomLon! * Math.PI) / 180 : chosen.terrain === 'mountain' ? -Math.PI / 2 : 0;
  const seen = [Math.cos(over), Math.sin(over)];
  for (let j = 0; j < size; j++) {
    for (let i = 0; i < size; i++) {
      const across = (2 * (i + 0.5)) / size - 1;
      const b = 1 - (2 * (j + 0.5)) / size;
      const d2 = across * across + b * b;
      if (d2 >= 1) continue;
      const out = Math.sqrt(1 - d2);
      const ahead = out * c - b * s;
      // (The lone mountain is seen from over its own longitude, 90 degrees west, and a storm in the Atlantic or the place of a forecast from over its.)
      const [x, a] = [ahead * seen[0] - across * seen[1], ahead * seen[1] + across * seen[0]];
      const z = out * s + b * c;
      const q = air?.(x, a, z);
      if (q) {
        wind[j * size + i] = q.wind;
        heat![j * size + i] = q.kelvin;
        fastest = Math.max(fastest, Math.abs(q.wind));
        kelvin[0] = Math.min(kelvin[0], q.kelvin);
        kelvin[1] = Math.max(kelvin[1], q.kelvin);
        continue;
      }
      const v = init(x, a, z).v;
      const u = (x * v[1] - a * v[0]) / Math.max(Math.hypot(x, a), 1e-9) / units.speed;
      wind[j * size + i] = u;
      fastest = Math.max(fastest, Math.abs(u));
      if (land) highest = Math.max(highest, (heat![j * size + i] = land(x, a, z)));
      else if (heat) heat[j * size + i] = balancedDepth(forcing, units.omega, 0, x, a, z);
    }
  }
  return { wind, fastest, heat, contrast: forcing.contrast, ...(land ? { ground: highest } : {}), ...(air ? { kelvin } : {}) };
}

/** Air in many layers over a point: the wind east at 250 hPa, or near the ground around the seed of a hurricane (m/s), and the temperature in the lowest layer. */
function airPictures(spec: SetupSpec) {
  const air = airFlow(spec.domain!.globe!);
  const K = air.layers;
  const sigma = airLevels(K);
  const out = new Float64Array(5 * K);
  const at = ['cyclone', 'atlantic'].includes(spec.domain!.globe!.flow!) ? 0.95 : 0.25;
  const jet = Array.from({ length: K }, (_, k) => Math.abs(0.5 * (sigma[k] + sigma[k + 1]) - at)).reduce((b, d, k, a) => (d < a[b] ? k : b), 0);
  const table = air.drive && driveTable(air.drive).table;
  const vapor = new Float64Array(K);
  const ground = meanExner(sigma[K - 1], 1, air.kappa) / air.cp / (1 - sigma[K - 1]);
  return (x: number, y: number, z: number) => {
    air.init.sample(x, y, z, out);
    air.moist?.vapor(x, y, z, vapor);
    // (Where heating drives the air: the temperature it pulls that near the ground toward.)
    if (air.drive) return { wind: (x * out[5 * jet + 2] - y * out[5 * jet + 1]) / Math.max(Math.hypot(x, y), 1e-9) / out[5 * jet] / air.speed, kelvin: driveGoal(table!, 1, drivePattern(air.drive.pattern, 0, 0, x, y, z), air.drive.floor) };
    return { wind: (x * out[5 * jet + 2] - y * out[5 * jet + 1]) / Math.max(Math.hypot(x, y), 1e-9) / out[5 * jet] / air.speed, kelvin: (out[5 * (K - 1) + 4] * ground) / (1 + 0.608 * vapor[K - 1]) };
  };
}

/** One of them drawn on a canvas, `lo` to `hi` over a color ramp. */
export function drawGlobe(canvas: HTMLCanvasElement, values: Float32Array, lo: number, hi: number, ramp: string) {
  const g = canvas.getContext('2d');
  if (!g) return;
  const size = Math.round(Math.sqrt(values.length));
  const small = document.createElement('canvas');
  small.width = small.height = size;
  const image = new ImageData(size, size);
  values.forEach((v, k) => {
    if (Number.isNaN(v)) return;
    const [r, gr, b] = sampleColormap(ramp, (v - lo) / (hi - lo));
    // (The rim fades over its last pixel.)
    const rim = (1 - Math.hypot((2 * ((k % size) + 0.5)) / size - 1, (2 * (Math.floor(k / size) + 0.5)) / size - 1)) * (size / 2);
    image.data.set([r, gr, b, 255 * Math.min(1, rim)], 4 * k);
  });
  small.getContext('2d')!.putImageData(image, 0, 0);
  g.setTransform(1, 0, 0, 1, 0, 0);
  g.clearRect(0, 0, canvas.width, canvas.height);
  const m = 0.04 * canvas.width;
  g.drawImage(small, m, m, canvas.width - 2 * m, canvas.height - 2 * m);
}
