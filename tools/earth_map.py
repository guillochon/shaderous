"""The heights of the Earth's land and sea floor that the view from space draws (src/sphere/earth/*.bin).

    python tools/earth_map.py GLOBAL_DIR ATLANTIC_DIR

Each folder holds .nc files (netCDF 3) of ETOPO1's surface of the ice (Amante & Eakins 2009, NOAA NESDIS NGDC-24, free to
use and pass on) from an ERDDAP server's griddap, cut in bands of latitude and named in their order: the whole globe at every 10 minutes
of arc, and 100 to 40 degrees west, 5 to 50 north at every minute.

A file is deflated (zlib), and src/sphere/earth_map.ts reads it: the heights in steps of 20 m over the sea and 50 m under it, never 0, each as its
difference from what the three before it (west, south, southwest) foretell, folded to a whole number >= 0; all the low bytes, then all the high.
"""
import glob
import os
import sys
import zlib

import numpy as np
from scipy.io import netcdf_file

LAND, SEA = 20, 50


def read(folder):
    parts = [netcdf_file(f, mmap=False).variables["altitude"][:].astype("f4") for f in sorted(glob.glob(os.path.join(folder, "*.nc")))]
    return np.concatenate(parts)


def median5(m):
    p = np.pad(m, 2, mode="edge")
    count = sum(p[j : j + m.shape[0], i : i + m.shape[1]].astype("i2") for j in range(5) for i in range(5))
    return (count > 12).astype("u1")


def steady(z):
    """Banks and marshes within a few meters of the sea's level flicker between land and sea: they are what most places around them are."""
    land = (z > 0).astype("u1")
    m = land
    for _ in range(3):
        m = np.where(np.abs(z) < 4, median5(m), land)
    return np.where(m > 0, np.maximum(z, 6), np.minimum(z, -6))


def pack(z):
    h = np.where(z > 0, np.maximum(1, np.round(z / LAND)), -np.maximum(1, np.round(-z / SEA))).astype("i4")
    p = np.pad(h, ((1, 0), (1, 0)))
    d = p[1:, 1:] - p[1:, :-1] - p[:-1, 1:] + p[:-1, :-1]
    f = np.where(d >= 0, 2 * d, -2 * d - 1).ravel()
    return zlib.compress(np.concatenate([(f & 255).astype("u1"), (f >> 8).astype("u1")]).tobytes(), 9)


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "..", "src", "sphere", "earth")
    # (The last column of the whole globe is the first again.)
    for name, z in (("globe", read(sys.argv[1])[:, :2160]), ("atlantic", steady(read(sys.argv[2])))):
        data = pack(z)
        with open(os.path.join(out, name + ".bin"), "wb") as f:
            f.write(data)
        print(name, z.shape, len(data))
