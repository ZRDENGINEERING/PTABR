"""Manning's n from a land cover raster. Read-only.

HEC's 2D manual gives each cell face the n at its center, or, as an option, the n of each segment
along the face. A point gets its n from, in this order: the calibration
region holding the point, the geometry's own value for that land cover, the land cover
layer's default, then the 2D area's n where there is no land cover. The land cover of a point is
that of the classification polygon holding it, else that of the raster.
"""
import numpy as np
import shapely

from . import geom_io
from .geom_io import LetRas
from .terrain import Raster


class LandCover:
    def __init__(self, raster, names, defaults, base, regions, drawn=()):
        self.raster = Raster(raster)
        self.names = names                  # raster value -> land cover name
        self.values = {**defaults, **base}  # land cover name -> n
        self.regions = regions              # (polygon, {land cover name: n})
        self.drawn = []                     # (polygon, its value in self.names)
        for poly, name in drawn:
            self.drawn.append((poly, -1 - len(self.drawn)))
            self.names = {**self.names, self.drawn[-1][1]: name}
        for poly, _ in self.drawn + regions:
            shapely.prepare(poly)

    def n_at(self, xy, rest):
        """n at each point; rest is used where there is no land cover."""
        ids = self.raster.at(xy[:, 0], xy[:, 1])
        taken = np.zeros(len(xy), bool)
        for poly, i in self.drawn:
            inside = shapely.contains_xy(poly, xy[:, 0], xy[:, 1])
            if (inside & taken).any():
                raise LetRas("Land cover polygons overlap at changed cells or faces; not supported yet")
            taken |= inside
            ids[inside] = i
        out = self._look_up(ids, self.values)
        taken = np.zeros(len(xy), bool)
        for poly, values in self.regions:
            inside = shapely.contains_xy(poly, xy[:, 0], xy[:, 1])
            if (inside & taken).any():
                raise LetRas("Manning's n calibration regions overlap at changed cells or faces; not supported yet")
            taken |= inside
            n = self._look_up(ids, values)
            out = np.where(inside & np.isfinite(n), n, out)
        out = np.where(np.isfinite(out), out, rest).astype(np.float32)
        if (out <= 0).any():
            names = {self.names.get(int(i), "no land cover") for i in np.unique(ids[(out <= 0) & np.isfinite(ids)])}
            raise LetRas(f"Manning's n is zero at changed cells or faces ({', '.join(sorted(names))})")
        return out

    def along(self, lines, rest):
        """(stations, n between them) for each line, cut where it enters a pixel or polygon with
        another n."""
        r, sta, xy = self.raster, [], []
        edges = self._crossings(lines)
        for i, line in enumerate(lines):
            d = np.diff(line, axis=0)
            length = np.hypot(*d.T)
            at = np.concatenate([[0], np.cumsum(length)])
            cuts = [at, edges.get(i, at)]
            for k, (start, step) in enumerate(((r.x0, r.dx), (r.y0, r.dy))):
                g = (line[:, k] - start) / step
                for a, b, s, size in zip(g[:-1], g[1:], at, length):
                    grid = np.arange(np.floor(min(a, b)) + 1, np.ceil(max(a, b)))
                    cuts.append(s + (grid - a) / (b - a) * size if len(grid) else grid)
            s = np.unique(np.concatenate(cuts))
            s = s[np.concatenate([[True], np.diff(s) > 1e-6])]
            mid = (s[:-1] + s[1:]) / 2
            sta.append(s)
            xy.append(np.column_stack([np.interp(mid, at, line[:, k]) for k in (0, 1)]))
        if not lines:
            return []
        n = np.split(self.n_at(np.vstack(xy), rest), np.cumsum([len(p) for p in xy])[:-1])
        out = []
        for s, v in zip(sta, n):
            new = np.flatnonzero(np.diff(v)) + 1
            out.append((s[np.concatenate([[0], new, [len(v)]])], v[np.concatenate([[0], new])]))
        return out

    def _crossings(self, lines):
        """{line index: stations where it crosses an edge of a polygon}."""
        out, lines = {}, np.array([shapely.LineString(p) for p in lines], object)
        for poly, _ in self.drawn + self.regions:
            edge = shapely.boundary(poly)
            shapely.prepare(edge)
            for i in np.flatnonzero(shapely.intersects(edge, lines)).tolist():
                p = shapely.points(shapely.get_coordinates(shapely.intersection(lines[i], edge)))
                out[i] = np.append(out.get(i, []), shapely.line_locate_point(lines[i], p))
        return out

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
