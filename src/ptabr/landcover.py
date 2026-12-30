"""Manning's n from a land cover raster. Read-only.

HEC's 2D manual gives each cell face the n at its center. In this order: the calibration
region holding the point, the geometry's own value for that land cover, the land cover
layer's default, then the 2D area's n where there is no land cover.
"""
import numpy as np
import shapely

from . import geom_io
from .geom_io import LetRas
from .terrain import Raster


class LandCover:
    def __init__(self, raster, names, defaults, base, regions):
        self.raster = Raster(raster)
        self.names = names                  # raster value -> land cover name
        self.values = {**defaults, **base}  # land cover name -> n
        self.regions = regions              # (polygon, {land cover name: n})

    def n_at(self, xy, rest):
        """n at each point; rest is used where there is no land cover."""
        ids = self.raster.at(xy[:, 0], xy[:, 1])
        out = self._look_up(ids, self.values)
        taken = np.zeros(len(xy), bool)
        for poly, values in self.regions:
            inside = shapely.contains_xy(poly, xy[:, 0], xy[:, 1])
            if (inside & taken).any():
                raise LetRas("Manning's n calibration regions overlap at changed cells or faces; not supported yet")
            taken |= inside
            n = self._look_up(ids, values)
            out = np.where(inside & np.isfinite(n), n, out)
        return np.where(np.isfinite(out), out, rest).astype(np.float32)

    def _look_up(self, ids, values):
        out = np.full(len(ids), np.nan)
        for i in np.unique(ids[np.isfinite(ids)]):
            out[ids == i] = values.get(self.names.get(int(i)), np.nan)
        return out


def for_area(geom, area):
    """The area's land cover, or None if it uses one n. A mesh without tables does not name
    its land cover yet; the geometry does."""
    name = area.attrs.get("Land Cover Filename") or geom.attrs.get("Land Cover Filename")
    return LandCover(*geom_io.read_land_cover(geom, name)) if name else None
