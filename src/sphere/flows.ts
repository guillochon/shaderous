// Initial states of a globe: the standard tests of the shallow-water equations on a sphere.
// Lengths are in the planet's radii, times in days of 86400 s and depths in units of the mean depth
// unless a flow says otherwise.
import type { ShallowState } from '../reference/shallow';
import type { UnitSystem } from '../units/units';
import { airLevels, EARTH_AIR, HOT_AIR, HOT_DAYS, hotAir, JUPITER_AIR, spotAir, ullrich, type AirPlanet, type AirSpec } from './air';
import { atlantic } from './atlantic';
import { cyclone } from './cyclone';
import { forecastAir, forecastTime, prepareForecast } from './forecast';
import { heldSuarez } from './drive';
import { saturation, TURBULENCE, type AirMoist } from './moist';
import { zoomOn, type GlobeZoom } from './grid';
import { HIGHEST, terrainHeights, type Terrain } from './terrain';
import { bankDepth, holdStorm, NO_FORCING, stormAt, type GlobeForcing, type GlobeHeat, type Storm } from './forcing';

/** The Earth of the tests: radius 6371.22 km, 7.292e-5 rad/s, g = 9.80616 m/s^2 (Williamson et al. 1992). */
export const EARTH = { radius: 6.37122e6, omega: 7.292e-5, g: 9.80616 };
const DAY = 86400;

/** The code's units: radii and days. `g` is that of a unit of depth, and `speed` a meter a second. */
export interface PlanetUnits {
  radius: number;
  omega: number;
  g: number;
  speed: number;
}
/** For an Earth whose depths are in units of H meters. */
export function earthUnits(H: number): PlanetUnits {
  return { radius: 1, omega: EARTH.omega * DAY, g: (EARTH.g * H * DAY * DAY) / (EARTH.radius * EARTH.radius), speed: DAY / EARTH.radius };
}
/** For a planet of a radius in meters that turns at `omega` radians a second, under a layer whose long waves run at `wave` m/s (the root of gravity times the mean depth). */
export function planetUnits(p: { radius: number; omega: number; wave: number }): PlanetUnits {
  const speed = DAY / p.radius;
  return { radius: 1, omega: p.omega * DAY, g: (p.wave * speed) ** 2, speed };
}

/**
 * Flow around an axis tilted by `tilt` from the planet's, with an angular speed that is a function
 * of the latitude about that axis, in balance. Only a flow about the planet's own axis (tilt 0), or
 * one in solid rotation with the spin tilted with it, is steady.
 */
function zonal(u: (lat: number) => number, h: (lat: number) => number): ShallowState {
  return (x, y, z) => {
    const c = Math.hypot(x, y);
    const lat = Math.atan2(z, c);
    const s = u(lat);
    return { h: h(lat), v: c > 0 ? [(-s * y) / c, (s * x) / c, 0] : [0, 0, 0] };
  };
}

/** The thinnest layer a flow in balance starts with, in mean depths: a wind that needs a thinner one starts weaker. */
const THIN_START = 0.2;

/**
 * Williamson et al. (1992) test 2: solid rotation in balance, once around in `days` (12). On a planet so
 * large, or with waves so slow, that the layer could not hold it, it takes longer. The test's depth is 1 at the
 * equator; with `level` it is 1 in the mean, as a setup's wave speed and heating take it to be.
 */
export function solidZonal(days = 12, units = earthUnits(2.94e4 / EARTH.g), level = false): { init: ShallowState; units: PlanetUnits } {
  const { g, omega } = units;
  const u0 = Math.min((2 * Math.PI) / days, Math.sqrt(omega * omega + 2 * g * (1 - THIN_START)) - omega);
  const drop = (units.omega * u0 + 0.5 * u0 * u0) / units.g;
  return { units, init: zonal((l) => u0 * Math.cos(l), (l) => 1 + (level ? drop / 3 : 0) - drop * Math.sin(l) ** 2) };
}

/**
 * Williamson et al. (1992) test 6: the Rossby-Haurwitz wave of four lobes, over a depth of 8 km at
 * the poles. In a layer of fixed depth it would turn eastward unchanged at `rate` radians a day;
 * with a free surface it turns a little slower.
 */
export function rossbyHaurwitz(): { init: ShallowState; units: ReturnType<typeof earthUnits>; rate: number } {
  const units = earthUnits(8e3);
  const w = 7.848e-6 * DAY;
  const R = 4;
  const O = units.omega;
  const rate = (R * (3 + R) * w - 2 * O) / ((1 + R) * (2 + R));
  return {
    units, rate,
    init: (x, y, z) => {
      const c = Math.hypot(x, y);
      const lon = Math.atan2(y, x);
      const cR = c ** R;
      const A = 0.5 * w * (2 * O + w) * c * c + 0.25 * w * w * cR * cR * ((R + 1) * c * c + (2 * R * R - R - 2)) - 0.5 * w * w * R * R * c ** (2 * R - 2);
      const B = ((2 * (O + w) * w) / ((R + 1) * (R + 2))) * cR * (R * R + 2 * R + 2 - (R + 1) ** 2 * c * c);
      const C = 0.25 * w * w * cR * cR * ((R + 1) * c * c - (R + 2));
      const east = w * c + w * c ** (R - 1) * (R * z * z - c * c) * Math.cos(R * lon);
      const north = -w * R * c ** (R - 1) * z * Math.sin(R * lon);
      const [cl, sl] = [Math.cos(lon), Math.sin(lon)];
      return { h: 1 + (A + B * Math.cos(R * lon) + C * Math.cos(2 * R * lon)) / units.g, v: [-sl * east - z * cl * north, cl * east - z * sl * north, c * north] };
    },
  };
}

/**
 * Galewsky, Scott & Polvani (2004): a jet of 80 m/s between latitudes of about 26 and 64 degrees north,
 * in balance over a mean depth of 10 km (a jet that the layer cannot hold starts weaker). With `bump` a hill in the depth sets off its instability: of their 120 m, or of so many meters.
 */
export function galewskyJet(bump: boolean | number, peak = 80, units = earthUnits(1e4)): { init: ShallowState; units: PlanetUnits } {
  const l0 = Math.PI / 7;
  const l1 = Math.PI / 2 - l0;
  const en = Math.exp(-4 / (l1 - l0) ** 2);
  let umax = peak * units.speed;
  const u = (l: number) => (l <= l0 || l >= l1 ? 0 : (umax / en) * Math.exp(1 / ((l - l0) * (l - l1))));
  // The depth in balance, by Simpson's rule from the south, on a fine table with linear interpolation of
  // its smooth integral (4e-7 radians between points at the jet).
  const N = 20000;
  const tab = new Float64Array(N + 1);
  const dl = (l1 - l0) / N;
  const slope = (l: number) => (-u(l) * (2 * units.omega * Math.sin(l) + Math.tan(l) * u(l))) / units.g;
  // (Across the jet the depth drops by a, from the spin, and by b, from the wind's own turn around the axis,
  // which grow as the wind and as its square: the share of the wind that leaves enough of the layer.)
  let a = 0;
  let b = 0;
  for (let i = 0; i < 400; i++) {
    const l = l0 + ((i + 0.5) * (l1 - l0)) / 400;
    a += (u(l) * 2 * units.omega * Math.sin(l) * (l1 - l0)) / 400 / units.g;
    b += (u(l) ** 2 * Math.tan(l) * (l1 - l0)) / 400 / units.g;
  }
  if (a + b > 1 - THIN_START) umax *= (Math.sqrt(a * a + 4 * b * (1 - THIN_START)) - a) / (2 * b);
  for (let i = 0; i < N; i++) tab[i + 1] = tab[i] + (dl / 6) * (slope(l0 + i * dl) + 4 * slope(l0 + (i + 0.5) * dl) + slope(l0 + (i + 1) * dl));
  const dh = (l: number) => {
    const s = Math.min(N, Math.max(0, (l - l0) / dl));
    const i = Math.min(N - 1, Math.floor(s));
    return tab[i] + (s - i) * (tab[i + 1] - tab[i]);
  };
  // Its mean over the sphere is 1.
  let mean = 0;
  const M = 20000;
  for (let i = 0; i < M; i++) {
    const l = -Math.PI / 2 + ((i + 0.5) * Math.PI) / M;
    mean += (dh(l) * Math.cos(l) * Math.PI) / M / 2;
  }
  const base = zonal(u, (l) => 1 - mean + dh(l));
  const hill = (bump === true ? 120 : +bump) / 1e4;
  if (!hill) return { units, init: base };
  return {
    units,
    init: (x, y, z) => {
      const s = base(x, y, z);
      const lat = Math.atan2(z, Math.hypot(x, y));
      const lon = Math.atan2(y, x);
      return { v: s.v, h: s.h + hill * Math.cos(lat) * Math.exp(-((3 * lon) ** 2)) * Math.exp(-((15 * (Math.PI / 4 - lat)) ** 2)) };
    },
  };
}

/**
 * Jets that blow east and west by turns, `jets` of each to a whole circle of latitude, over deep
 * fluid that moves as they do, so that the layer is of even depth and nothing pushes it (Ingersoll &
 * Cuong 1981). Between two of them south of the equator, where the winds on either side turn as an anticyclone does, a large storm and
 * smaller ones of the same sense, as `storms` says.
 */
export function bandedJets(peak: number, jets: number, units: PlanetUnits, storms: Storm[], bank: GlobeForcing['bank'] = NO_FORCING.bank): { init: ShallowState; units: PlanetUnits; deep: Pick<GlobeForcing, 'deep' | 'jets' | 'bank'>; dye: (x: number, y: number, z: number) => number } {
  const w0 = peak * units.speed;
  // (Past nine of its radii a storm adds exp(-40) of its wind: nothing, in 64 bits.)
  const held = storms.map((s) => ({ ...holdStorm(s, units), near: Math.cos(Math.min(Math.PI, 9 * s.size)) }));
  return {
    units, deep: { deep: w0, jets, bank },
    init: (x, y, z) => {
      const lat = Math.asin(Math.min(1, Math.max(-1, z)));
      const w = w0 * Math.cos(jets * lat);
      const s = { h: bankDepth(bank, lat), v: [-w * y, w * x, 0] as [number, number, number] };
      for (const storm of held) {
        if (x * storm.at[0] + y * storm.at[1] + z * storm.at[2] < storm.near) continue;
        const a = stormAt(storm, units, x, y, z);
        s.h += a.h;
        for (let i = 0; i < 3; i++) s.v[i] += a.v[i];
      }
      s.h = Math.max(s.h, 0.05);
      return s;
    },
    // Bands of the jets' own width, half and half, with the storms marked over them.
    dye: (x, y, z) => {
      let c = 0.3 + 0.2 * Math.cos(jets * Math.asin(Math.min(1, Math.max(-1, z))));
      for (const s of held) {
        const d = Math.acos(Math.min(1, Math.max(-1, x * s.at[0] + y * s.at[1] + z * s.at[2]))) / s.size;
        c += (1 - c) * Math.exp(-0.5 * (d / 1.1) ** 4);
      }
      return c;
    },
  };
}

/** A point of the unit sphere, from degrees. */
const place = (lon: number, lat: number): [number, number, number] => {
  const [a, b] = [(lon * Math.PI) / 180, (lat * Math.PI) / 180];
  return [Math.cos(b) * Math.cos(a), Math.cos(b) * Math.sin(a), Math.sin(b)];
};

/** The jets of the red spot's setup: that many each way around a circle of latitude. */
const SPOT_JETS = 14;
/** The latitude (degrees) midway between its first westward jet south of the equator and the eastward one after it. */
export const SPOT_LAT = -270 / SPOT_JETS;
/** Its storms: the spot, and small ones around the planet between the same two jets: longitude (degrees), size (radii) and share of the spot's wind. */
export const SPOT_STORMS: readonly (readonly [number, number, number])[] = [[40, 0.07, 1], [80, 0.03, 0.6], [115, 0.025, 0.5], [150, 0.035, 0.6], [-170, 0.025, 0.5], [-120, 0.03, 0.6], [-70, 0.035, 0.6], [-10, 0.03, 0.6]];

/**
 * The bank under the spot's lane. The spin's part along the vertical grows toward the pole, which would send a
 * storm drifting equatorward and wear it down into waves. Where the layer is deeper in nearly the same proportion, a
 * parcel that moves north or south gains little spin of its own (the potential vorticity is nearly even), and
 * storms last: this share of that proportion, which measured best (0.6 to 0.9 differ little).
 */
const SPOT_BANK = 0.75;
const spotBank = (): GlobeForcing['bank'] => {
  const lat = (SPOT_LAT * Math.PI) / 180;
  const width = 0.12;
  return { lat, width, size: (SPOT_BANK * width) / Math.tan(lat) };
};

/**
 * A setup document's globe (domain.globe): the planet, the flow it starts from and what drives it, in
 * the units a person would give. What is left out is the Earth's, or off.
 */
export interface GlobeSetup {
  flow?: (typeof GLOBE_FLOWS)[number];
  /** The jets' top speed, m/s. */
  peak?: number;
  /** The hill in the depth that sets the jet stream off, m. */
  bump?: number;
  /** The red spot's strongest wind, m/s. */
  spot?: number;
  /** The planet's radius in km, and the hours it takes to turn once (against the stars). */
  radius?: number;
  day?: number;
  /** The speed of long waves, m/s: the root of gravity (as the layer feels it) times the mean depth. */
  wave?: number;
  heat?: GlobeHeat;
  /** The ground: level, a lone mountain 2000 m high, or the Earth's; and how many times its height it has. */
  terrain?: Terrain;
  relief?: number;
  /** The pattern's size, in mean depths, and the days the depth takes to follow it. */
  contrast?: number;
  tRad?: number;
  /** The days that drag takes to stop a wind; 0 for no drag. */
  tDrag?: number;
  /** Random eddies: the rms wind they would stir up in a day from rest, m/s, and how many waves of them go around the planet. */
  stir?: number;
  eddies?: number;
  /** Air in many layers (src/sphere/air.ts): how many; for 'storms' the push that sets the jets off, m/s; and the air's temperature near the ground at the equator and the poles, K. */
  layers?: number;
  push?: number;
  warm?: number;
  cold?: number;
  /** 'hotair': how much warmer than the mean the star would make the air right under it, near the bottom, K. */
  dayside?: number;
  /** 'storms', 'climate': the air holds water vapor, which rains out and frees heat. The temperature of the sea (at the equator), K. */
  moist?: boolean;
  sea?: number;
  /** Air in many layers: it may speed up and down; else every column is in hydrostatic balance. */
  vertical?: boolean;
  /** Moist air: clouds go with the wind, and the rain falls through the air and evaporates (src/sphere/drops.ts). Absent: rain reaches the ground at once. */
  clouds?: boolean;
  /** Moist air: how fast it cools by radiation, K a day (AirMoist.cooling). */
  cooling?: number;
  /** 'atlantic': where the weak storm starts, degrees north and east. */
  stormLat?: number;
  stormLon?: number;
  /** The grid's cells crowd around a place: how many times smaller they are there than on an even grid, and where, degrees north and east. */
  zoom?: number;
  zoomLat?: number;
  zoomLon?: number;
  /** 'cyclone', 'atlantic': how far the pressure in the first weak storm lies below the rest, hPa. */
  depth?: number;
  /** 'forecast': how many hours before the newest analysis of the weather it starts, or the time ('2026-12-31T12', UTC) of the one it starts from, which goes before that. */
  back?: number;
  cycle?: string;
  /** 'forecast': start from the analysis's points every half a degree, not every quarter. */
  coarse?: boolean;
  /** A forecast's: around the place, start from NOAA's 3 km analysis with its clouds and rain (src/sphere/hrrr.ts), where that reaches. */
  regional?: boolean;
  /** 'deepspot': the extra wind to the east at the bottom, below the spot, m/s. */
  deep?: number;
}
export const GLOBE_FLOWS = ['jet', 'zonal', 'mountain', 'rest', 'spot', 'storms', 'climate', 'cyclone', 'atlantic', 'forecast', 'hotair', 'deepspot'] as const;
/** The flows of air in many layers (src/sphere/air.ts); the others are one layer of fluid. */
export const AIR_FLOWS: readonly GlobeSetup['flow'][] = ['storms', 'climate', 'cyclone', 'atlantic', 'forecast', 'hotair', 'deepspot'];
/** Whether that air holds water: always over a hurricane's sea and in a forecast, and where the setup asks for it over a storm track or a heated Earth. */
export const moistAir = (s: GlobeSetup | undefined): boolean => !!s && (s.flow === 'cyclone' || s.flow === 'atlantic' || s.flow === 'forecast' || ((s.flow === 'storms' || s.flow === 'climate') && !!s.moist));
/** Whether air in many layers may speed up and down: only where the setup says so (the dialog writes it for a forecast), so that its box shows what runs. */
export const risingAir = (s: GlobeSetup | undefined): boolean => airLayers(s) > 0 && !!s!.vertical;
/** Whether moist air has clouds, and rain that takes its time to fall: where the setup says so, as with `vertical`. */
export const cloudyAir = (s: GlobeSetup | undefined): boolean => moistAir(s) && !!s!.clouds;
/** Those that heating drives (src/sphere/drive.ts). */
export const DRIVEN_FLOWS: readonly GlobeSetup['flow'][] = ['climate', 'hotair'];
/** Whether a planet has air in many layers, and how many: 0 for one layer of fluid. */
export const airLayers = (s: GlobeSetup | undefined): number => (s && AIR_FLOWS.includes(s.flow) ? Math.min(60, Math.max(5, Math.round(s.layers ?? flowStart(s).layers ?? 30))) : 0);
/** What a flow of air in many layers takes where the setup gives nothing else: the setup dialog writes these when it is chosen. */
const EARTHLY = { radius: 6371.22, day: 23.934 };
const FLOW_START: { [F in (typeof GLOBE_FLOWS)[number]]?: GlobeSetup } = {
  mountain: { ...EARTHLY, peak: 20, wave: 241.75, terrain: 'mountain', relief: 1 },
  storms: { ...EARTHLY, layers: 30, push: 1, warm: 310, cold: 240 },
  climate: { ...EARTHLY, layers: 20, push: 1, warm: 315, cold: 255, tRad: 40, tDrag: 1 },
  cyclone: { radius: 3185.61, day: 23.934, layers: 30, sea: 302.15, depth: 11.15 },
  atlantic: { ...EARTHLY, layers: 30, sea: 303.15, depth: 14, stormLat: 20.5, stormLon: -56.5, terrain: 'earth', relief: 1, zoom: 6, zoomLat: 28, zoomLon: -75.5 },
  forecast: { ...EARTHLY, layers: 30, terrain: 'earth', relief: 1, zoom: 8, zoomLat: 32.7157, zoomLon: -117.1611, back: 0, vertical: true, clouds: true, cooling: 1.2 },
  hotair: { radius: 1e5, day: 83.11, layers: 20, dayside: 300, tRad: +HOT_DAYS.toFixed(3), tDrag: 0 },
  deepspot: { radius: 71492, day: 9.925, layers: 20, peak: 80, spot: 120, deep: 200 },
};
/** The place that a setup's cells crowd around; null for an even grid. */
export function globeZoomOf(given: GlobeSetup): GlobeZoom | null {
  const s = { ...flowStart(given), ...given };
  return zoomOn(s.zoomLon ?? 0, s.zoomLat ?? 0, Math.min(MAX_ZOOM, s.zoom ?? 1));
}
/** The most that a grid's cells crowd: those on the far side are then as many times larger. */
export const MAX_ZOOM = 10;
export const flowStart = (s: GlobeSetup): GlobeSetup => FLOW_START[s.flow ?? 'jet'] ?? {};
/** The most the equator may be warmer than the poles, K: the balanced air was checked up to it, with no temperature under 100 K. */
export const AIR_CONTRAST = 120;
/** The planet whose air a flow has: its gas and gravity. */
const airPlanet = (s: GlobeSetup): AirPlanet => (s.flow === 'deepspot' ? JUPITER_AIR : s.flow === 'hotair' ? HOT_AIR : EARTH_AIR);
/** A forecast's weather, to be fetched before its air is asked for, and its place: that of the small cells. */
export function forecastOf(given: GlobeSetup) {
  const s = { ...flowStart(given), ...given };
  return { prepare: (progress?: (share: number) => void) => prepareForecast(s, progress), time: () => forecastTime(s), lon: s.zoomLon!, lat: s.zoomLat! };
}
/** The state a planet's air in many layers starts from, and what drives it. */
export function airFlow(given: GlobeSetup): AirSpec {
  const air = airState(given);
  const moist = air.moist && { ...air.moist, ...(cloudyAir(given) ? { clouds: true } : {}), ...(given.cooling ? { cooling: given.cooling } : {}) };
  return { ...air, ...(moist ? { moist } : {}), ...(risingAir(given) ? { vertical: true } : {}) };
}
function airState(given: GlobeSetup): AirSpec {
  const s = { ...flowStart(given), ...given };
  const p = planetOf(s);
  const planet = { ...airPlanet(s), radius: p.radius, omega: p.omega };
  if (s.flow === 'hotair') return hotAir(airLayers(s), s.dayside, Math.max(s.tRad!, 0.01), s.tDrag, planet);
  if (s.flow === 'deepspot') {
    // (The jets are moved so that the spot sits beside a westward one, where the wind's own curve makes up for part of the change of the spin with latitude.)
    const rad = Math.PI / 180;
    return spotAir(airLayers(s), {
      peak: s.peak!, jets: SPOT_JETS, shift: 45 * rad, deep: s.deep!, lat: SPOT_LAT * rad, width: 0.25,
      storms: SPOT_STORMS.map(([lon, size, share]) => ({ at: place(lon, SPOT_LAT), size, wind: share * s.spot! })),
    }, planet);
  }
  if (s.flow === 'atlantic') return atlantic(airLayers(s), { lon: s.stormLon!, lat: Math.max(s.stormLat!, 3), depth: s.depth!, sea: s.sea! }, terrainHeights(s.terrain, reliefOf(s)), planet);
  if (s.flow === 'forecast') return forecastAir(airLayers(s), s, reliefOf(s), planet);
  if (s.flow === 'cyclone') return cyclone(airLayers(s), { sea: s.sea, depth: s.depth }, planet);
  const climate = s.flow === 'climate';
  const warm = s.warm!;
  const cold = Math.min(warm, Math.max(s.cold!, warm - AIR_CONTRAST));
  const air = ullrich(airLayers(s), s.push, warm, cold, planet, { south: climate, ground: terrainHeights(s.terrain, reliefOf(s)) ?? undefined });
  const water = s.moist ? { moist: moistBelt(planet, air.layers, s.sea ?? 300, climate) } : {};
  return climate ? { ...air, ...water, drive: heldSuarez(air.kappa, { warm, contrast: warm - cold, days: Math.max(s.tRad!, 0.01), dragDays: s.tDrag }) } : { ...air, ...water };
}
/**
 * Water for the balanced jets: the sea of Thatcher & Jablonowski (2016), warmest at the equator and 271 K at the poles, and vapor
 * at the start as in Ullrich et al. (2014)'s moist test, a bell in latitude and pressure. A heated Earth has its own drag and
 * a stronger exchange with the sea, as Thatcher & Jablonowski's; a storm track the friction of Reed & Jablonowski (2012).
 */
function moistBelt(p: AirPlanet, layers: number, sea: number, climate: boolean): AirMoist {
  const sigma = airLevels(layers);
  return {
    sea, poles: Math.min(271, sea), width: (26 * Math.PI) / 180, exchange: climate ? 4.4e-3 : 1.1e-3, friction: !climate, ...TURBULENCE,
    // (A mixing as strong as the storms' own: with four times their exchange and all their depth it rained twice as much as in the published test.)
    ...(climate ? { deep: TURBULENCE.deep / 4 } : {}), R: p.R, cp: p.cp, g: p.g,
    vapor: (_x, _y, z, out) => {
      const lat = Math.asin(Math.min(1, Math.max(-1, z)));
      const most = Math.min(0.018, 0.75 * saturation(1e5, sea, p.R));
      for (let k = 0; k < layers; k++) {
        const s = 0.5 * (sigma[k] + sigma[k + 1]);
        out[k] = s < 0.1 ? 1e-12 : most * Math.exp(-((lat / ((2 * Math.PI) / 9)) ** 4) - (((s - 1) * 1e5) / 34000) ** 2);
      }
    },
  };
}

/** Each flow's own wave speed where the setup gives none: the depths of the papers' tests on Earth, else 10 km of it. */
const flowWave = (s: GlobeSetup) => Math.sqrt(s.flow === 'zonal' ? 2.94e4 : EARTH.g * 1e4);
const planetOf = (s: GlobeSetup) => ({
  radius: 1e3 * (s.radius ?? flowStart(s).radius ?? EARTH.radius / 1e3),
  omega: (s.day ?? flowStart(s).day) === undefined ? EARTH.omega : (2 * Math.PI) / (3600 * (s.day ?? flowStart(s).day!)),
  wave: s.wave ?? flowStart(s).wave ?? flowWave(s),
});

/** Whether a setup's planet can be shown as from space: it has the Earth's land, or clouds over a sea. */
export const spaceOf = (s: GlobeSetup): { km: number; earth: boolean } | undefined => {
  const earth = reliefOf(s) > 0 && { ...flowStart(s), ...s }.terrain === 'earth';
  return earth || moistAir(s) ? { km: planetOf(s).radius / 1000, earth } : undefined;
};

/** The physical units of a setup's globe: its radius and a day, and depths of the mean one, for a fluid of 1 kg/m^3 under the Earth's gravity. */
export function globeUnitSystem(s: GlobeSetup): UnitSystem {
  const p = planetOf(s);
  // (Air in many layers: its unit of pressure is the ground's mean, 1000 hPa, whose weight is that of p / g on each square meter.)
  const column = airLayers(s) ? 1e5 / airPlanet(s).g : p.wave ** 2 / EARTH.g;
  return { name: 'planet', length: p.radius, mass: column * p.radius ** 2, time: DAY };
}

export function globeForcing(s: GlobeSetup): GlobeForcing {
  const { speed } = planetUnits(planetOf(s));
  const heat = s.heat ?? 'none';
  return {
    ...NO_FORCING, heat,
    heatRate: heat === 'none' ? 0 : 1 / Math.max(s.tRad ?? 1, 0.01),
    contrast: s.contrast ?? 0.2,
    dragRate: s.tDrag ? 1 / Math.max(s.tDrag, 0.01) : 0,
    // (Kicks that add up at random: half the mean square speed grows by this much a day.)
    stir: 0.5 * ((s.stir ?? 0) * speed) ** 2,
    eddies: s.eddies ?? 42,
  };
}

/** The flows whose ground may have mountains: the others need it as it is. */
export const HILLY_FLOWS: readonly GlobeSetup['flow'][] = ['jet', 'zonal', 'mountain', 'rest', 'storms', 'climate', 'atlantic', 'forecast'];
/** The most of the layer's mean depth that a mountain may fill. */
const HIGHEST_SHARE = 0.6;
/** How many times its own height the ground of a setup has: less than it asks for where one layer of fluid would not cover it. */
export function reliefOf(given: GlobeSetup): number {
  const s = { ...flowStart(given), ...given };
  if (!HILLY_FLOWS.includes(s.flow ?? 'jet') || !s.terrain || s.terrain === 'flat') return 0;
  const relief = Math.max(0, s.relief ?? 1);
  if (airLayers(s)) return relief;
  return Math.min(relief, (HIGHEST_SHARE * planetOf(s).wave ** 2) / EARTH.g / HIGHEST[s.terrain]);
}

export function globeFlow(s: GlobeSetup): GlobeFlow {
  const f = levelFlow(s);
  const { g, speed } = f.units;
  const heights = terrainHeights({ ...flowStart(s), ...s }.terrain, reliefOf(s));
  if (!heights || airLayers(s)) return f;
  // (Heights are under the Earth's gravity, as the depths are.)
  const unit = (EARTH.g * speed * speed) / g;
  const ground = (x: number, y: number, z: number) => unit * heights(x, y, z);
  return {
    ...f, ground,
    init: (x, y, z) => {
      const a = f.init(x, y, z);
      return { h: Math.max(a.h - ground(x, y, z), 0.05), v: a.v };
    },
  };
}
export interface GlobeFlow {
  init: ShallowState;
  units: PlanetUnits;
  forcing: GlobeForcing;
  dye?: (x: number, y: number, z: number) => number;
  /** The ground under the layer, in units of depth. */
  ground?: (x: number, y: number, z: number) => number;
}
function levelFlow(s: GlobeSetup): GlobeFlow {
  const units = planetUnits(planetOf(s));
  const forcing = globeForcing(s);
  switch (s.flow) {
    case 'zonal': return { ...solidZonal(12, units, true), forcing };
    // (Williamson et al. test 5: solid rotation whose depth is the mean one at the equator.)
    case 'mountain': return { ...solidZonal((2 * Math.PI) / Math.max((s.peak ?? 20) * units.speed, 1e-9), units), forcing };
    case 'rest': return { units, forcing, init: () => ({ h: 1, v: [0, 0, 0] }) };
    case 'spot': {
      // (Counterclockwise south of the equator: an anticyclone.)
      const wind = (s.spot ?? 100) * units.speed;
      const f = bandedJets(s.peak ?? 50, SPOT_JETS, units, SPOT_STORMS.map(([lon, size, share]) => ({ at: place(lon, SPOT_LAT), size, wind: share * wind })), spotBank());
      return { init: f.init, units, dye: f.dye, forcing: { ...forcing, ...f.deep } };
    }
    default: return { ...galewskyJet(s.bump ?? 120, s.peak ?? 80, units), forcing };
  }
}
