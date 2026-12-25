// The Earth's land and sea floor for the view from space (render/earth.wgsl): heights at every 10 minutes of arc, and at every
// minute over the western Atlantic and its coasts. tools/earth_map.py makes the files. They are fetched when that view is first shown.
export interface EarthMap {
  /** Degrees: the first point (the southwest) and the points' spacing. */
  lon: number;
  lat: number;
  step: number;
  width: number;
  height: number;
  /** Row by row from the south: meters over the sea in steps of LAND, under it in steps of SEA, never 0. */
  code: Int16Array;
}
const LAND = 20;
const SEA = 50;
const MAPS = {
  globe: { url: () => new URL('./earth/globe.bin', import.meta.url), lon: -180, lat: -90, step: 1 / 6, width: 2160, height: 1081 },
  atlantic: { url: () => new URL('./earth/atlantic.bin', import.meta.url), lon: -100, lat: 5, step: 1 / 60, width: 3601, height: 2701 },
};
export type EarthMapName = keyof typeof MAPS;
export const heightOf = (code: number): number => code * (code > 0 ? LAND : SEA);

/** A file's bytes, inflated, as the codes of its points. */
export function unpackEarth(b: Uint8Array, width: number, height: number): Int16Array {
  const n = width * height;
  if (b.length !== 2 * n) throw new Error(`the map of the Earth: ${b.length} bytes, expected ${2 * n}`);
  const out = new Int16Array(n);
  for (let j = 0, q = 0; j < height; j++)
    for (let i = 0; i < width; i++, q++) {
      const f = b[q] | (b[n + q] << 8);
      const west = i ? out[q - 1] : 0;
      const south = j ? out[q - width] : 0;
      out[q] = (f & 1 ? -(f + 1) / 2 : f / 2) + west + south - (i && j ? out[q - width - 1] : 0);
    }
  return out;
}

async function bytesOf(url: URL): Promise<Uint8Array> {
  if (url.protocol !== 'file:') {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`the map of the Earth: ${r.status}`);
    return new Uint8Array(await r.arrayBuffer());
  }
  // (Under Node, the unit tests: as eos/table.ts loadTableData.)
  const fsName = 'node:fs/promises';
  const { readFile } = (await import(/* @vite-ignore */ fsName)) as { readFile: (u: URL) => Promise<Uint8Array> };
  return readFile(url);
}
const kept = new Map<EarthMapName, Promise<EarthMap>>();
export function earthMap(name: EarthMapName): Promise<EarthMap> {
  let p = kept.get(name);
  if (!p) {
    const { url, ...place } = MAPS[name];
    p = bytesOf(url()).then(async (packed) => {
      const stream = new Blob([packed as Uint8Array<ArrayBuffer>]).stream().pipeThrough(new DecompressionStream('deflate'));
      return { ...place, code: unpackEarth(new Uint8Array(await new Response(stream).arrayBuffer()), place.width, place.height) };
    });
    // (A fetch that failed is tried again the next time.)
    p.catch(() => kept.delete(name));
    kept.set(name, p);
  }
  return p;
}
