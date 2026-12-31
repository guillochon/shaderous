// The view of a planet from space: its map of the Earth, its noise, its camera, and which planets have it.
import { describe, expect, it } from 'vitest';
import { PRESET_IDS, presetSpec } from '../../src/presets';
import { assemble } from '../../src/gpu/shaders';
import { noiseCube } from '../../src/render/earth_ground';
import { cameraFrame, defaultView, globePoint, spaceView } from '../../src/render/renderer';
import { earthMap, heightOf, unpackEarth, type EarthMap } from '../../src/sphere/earth_map';
import { spaceOf } from '../../src/sphere/flows';

const at = (m: EarthMap, lat: number, lon: number) => heightOf(m.code[Math.round((lat - m.lat) / m.step) * m.width + Math.round((lon - m.lon) / m.step)]);

describe('the map of the Earth', () => {
  it('unpacks what each point differs by from its neighbors', () => {
    // 3 -2 / 5 1, as the differences 3 -5 / 2 1.
    const folded = [6, 9, 4, 2];
    expect([...unpackEarth(Uint8Array.from([...folded, 0, 0, 0, 0]), 2, 2)]).toEqual([3, -2, 5, 1]);
    expect(() => unpackEarth(new Uint8Array(3), 2, 2)).toThrow();
  });
  it('has the land, the mountains and the deep sea where they are', async () => {
    const [globe, fine] = await Promise.all([earthMap('globe'), earthMap('atlantic')]);
    expect(at(globe, 28, 87)).toBeGreaterThan(4000); // the Himalaya
    expect(at(globe, 11.33, 142.2)).toBeLessThan(-7000); // the Mariana Trench
    expect(at(globe, 48.85, 2.35)).toBeGreaterThan(0); // Paris
    expect(at(globe, -85, 40)).toBeGreaterThan(2000); // Antarctica's ice
    for (const [lat, lon, land] of [[25.8, -80.4, true], [35.6, -78.6, true], [18.2, -66.4, true], [25, -90, false], [32.3, -76, false], [24.3, -81.5, false]] as const) {
      expect(at(fine, lat, lon) > 0, `${lat} ${lon}`).toBe(land);
      expect(at(globe, lat, lon) > 0, `${lat} ${lon}`).toBe(land);
    }
    expect(fine.code.includes(0) || globe.code.includes(0)).toBe(false);
  });
});

it('the noise of the clouds repeats, and has the spread that the shader takes it to have', () => {
  const c = noiseCube();
  const N = 64;
  let [m, s] = [0, 0];
  for (const v of c) m += v / 255 / c.length;
  for (const v of c) s += (v / 255 - m) ** 2 / c.length;
  const unit = Number(/NOISE_UNIT = ([\d.]+);/.exec(assemble('render/earth.wgsl'))![1]);
  expect(m).toBeCloseTo(0.5, 1);
  expect(unit * Math.sqrt(s)).toBeCloseTo(1, 1);
  // (No seam where the cube meets its copy: no larger a step than inside it.)
  let [seam, inside] = [0, 0];
  for (let q = 0; q < N * N; q++) {
    seam = Math.max(seam, Math.abs(c[N * q] - c[N * q + N - 1]));
    inside = Math.max(inside, Math.abs(c[N * q + 30] - c[N * q + 31]));
  }
  expect(seam).toBeLessThanOrEqual(1.5 * inside);
});

describe('the camera that leans over a globe', () => {
  const v = { ...defaultView(), mode: 'volume' as const, yaw: -1.2, pitch: 0.5, dist: 0.9 };
  it('keeps the place in the middle of the view, and its distance from it', () => {
    const straight = globePoint(v, 1.6, 0, 0)!;
    for (const tilt of [0.3, 0.8, 1.3]) {
      const t = { ...v, tilt };
      const on = globePoint(t, 1.6, 0, 0)!;
      expect(on[0]).toBeCloseTo(straight[0], 9);
      expect(on[1]).toBeCloseTo(straight[1], 9);
      const f = cameraFrame(t, 1.6);
      const [lon, lat] = [2 * Math.PI * (on[0] - 0.5), Math.PI * (on[1] - 0.5)];
      const p = [Math.cos(lat) * Math.cos(lon), Math.cos(lat) * Math.sin(lon), Math.sin(lat)].map((x) => x / 2);
      expect(Math.hypot(...f.eye.map((x, i) => x - p[i]))).toBeCloseTo(0.4, 9);
      const dot = (a: number[], b: number[]) => a.reduce((s, x, i) => s + x * b[i], 0);
      for (const [a, b, w] of [[f.fwd, f.fwd, 1], [f.up, f.up, 1], [f.fwd, f.up, 0], [f.fwd, f.right, 0], [f.up, f.right, 0]] as const) expect(dot(a, b)).toBeCloseTo(w, 9);
      // The horizon's side of the picture is north.
      expect(globePoint(t, 1.6, 0, 0.01)![1]).toBeGreaterThan(on[1]);
    }
  });
});

describe('which planets are shown from space', () => {
  it('are those with the Earth’s land or with water in their air', () => {
    const has = PRESET_IDS.filter((id) => { const g = presetSpec(id)?.domain?.globe; return g && spaceOf(g); });
    expect(has.sort()).toEqual(['earth-mountains', 'earth-rain', 'hurricane', 'hurricane-atlantic', 'local-forecast']);
    expect(spaceOf(presetSpec('hurricane-atlantic')!.domain!.globe!)).toEqual({ km: 6371.22, earth: true });
    expect(spaceOf(presetSpec('hurricane')!.domain!.globe!)).toMatchObject({ earth: false });
    expect(spaceOf({ flow: 'climate', layers: 20, terrain: 'earth', relief: 0 })).toBeUndefined();
  });
  it('and only on the globe, where the air in depth is not', () => {
    const cfg = { problem: { globe: { space: { km: 1, earth: true } } } };
    const v = { mode: 'volume' as const, airVolume: false, fromSpace: true };
    expect(spaceView(cfg, v)).toBe(true);
    expect(spaceView(cfg, { ...v, airVolume: true })).toBe(false);
    expect(spaceView(cfg, { ...v, mode: 'slice' })).toBe(false);
    expect(spaceView({ problem: { globe: {} } }, v)).toBe(false);
  });
});
