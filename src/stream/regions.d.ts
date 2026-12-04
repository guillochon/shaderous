// Types of stream/regions.js (plain JavaScript, so the relay in Node reads it as it is).

/** A box in fractions of the domain (0 to 1 on each axis) wanted down to `level`. */
export interface Region {
  lo: number[];
  hi: number[];
  level: number;
}

/** A mesh's leaves: level, and position (3 per leaf), with the root grid and block sizes in cells. */
export interface RegionMesh {
  levels: ArrayLike<number>;
  locations: ArrayLike<number>;
  rootSize: number[];
  blockSize: number[];
}

export declare function regionCaps(m: RegionMesh, base: number, regions: Region[]): Int32Array;
export declare function cappedMesh(m: Pick<RegionMesh, 'levels' | 'locations'>, caps: ArrayLike<number>): { levels: number[]; locations: number[]; nodes: number };
