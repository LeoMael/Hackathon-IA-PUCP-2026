"""Helpers used by the advection features of st_unet / models/inference.py.

Reconstructed: the original module was not committed. `interp_shifted_gfs` samples the
GFS bilinearly at the WRF points displaced by (dlat, dlon) degrees, so
`interp_shifted_gfs(X, grid, +0.25, 0) - G` is the GFS gradient seen one GFS cell to the north.
"""
import os

import numpy as np
from scipy.interpolate import RegularGridInterpolator

_SIGN = float(os.environ.get("ADV_SIGN", "1"))


def interp_shifted_gfs(values, grid, dlat, dlon, batch_size=64):
    lat, lon = np.meshgrid(np.asarray(grid["wrf_lats"]) + _SIGN * dlat,
                           np.asarray(grid["wrf_lons"]) + _SIGN * dlon, indexing="ij")
    points = np.stack((lat, lon), axis=-1)
    out = np.empty((len(values), *lat.shape, values.shape[-1]), dtype=np.float32)
    for s in range(0, len(values), batch_size):
        b = values[s:s + batch_size]
        f = RegularGridInterpolator((grid["gfs_lats"], grid["gfs_lons"]), np.moveaxis(b, 0, 2),
                                    bounds_error=False, fill_value=None)
        out[s:s + len(b)] = np.moveaxis(f(points), 2, 0)
    return out


def build_solar_geometry(abs_hours, grid):
    raise NotImplementedError("Solar-geometry features are not used by the production checkpoints.")
