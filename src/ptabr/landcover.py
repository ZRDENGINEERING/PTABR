"""Manning's n and percent impervious from a land cover raster. Read-only.

HEC's 2D manual gives each cell face the n at its center, or, as an option, the n of each segment
along the face. A point gets its n from, in this order: the calibration
region holding the point, the geometry's own value for that land cover, the land cover
layer's default, then the 2D area's n where there is no land cover. The land cover of a point is
that of the classification polygon holding it, else that of the raster.

With Composite Classification Values in Cells, a cell gets composite values. The manual names the
option without a formula. Here: the average over the cell's area, and the land cover with the
largest share as its class.
"""
import numpy as np
import shapely

from . import geom_io
from .geom_io import LetRas
from .terrain import Raster, covered


class LandCover:
    def __init__(self, raster, names, defaults, base, regions, drawn=()):
        self.raster = Raster(raster)
        self.names = names                  # raster value -> land cover name
        self.values = {**defaults, **base}  # land cover name -> n
        self.regions = regions              # (polygon, {land cover name: n})
        self.codes = {}                     # value in self.names -> class number in the geometry file
        self.drawn = []                     # (polygon, its value in self.names)
        for poly, name in drawn:
            self.drawn.append((poly, -1 - len(self.drawn)))
            self.names = {**self.names, self.drawn[-1][1]: name}
        for poly, _ in self.drawn + regions:
            shapely.prepare(poly)

    def ids_at(self, xy):
        """Land cover at each point, as a value in self.names; NaN if there is none."""
        ids = self.raster.at(xy[:, 0], xy[:, 1])
        taken = np.zeros(len(xy), bool)
        for poly, i in self.drawn:
            inside = shapely.contains_xy(poly, xy[:, 0], xy[:, 1])
            if (inside & taken).any():
                raise LetRas("Land cover polygons overlap at changed cells or faces; not supported yet")
            taken |= inside
            ids[inside] = i
        return ids

    def n_at(self, xy, rest):
        """n at each point; rest is used where there is no land cover."""
        ids = self.ids_at(xy)
        out = self.look_up(ids, self.values)
        taken = np.zeros(len(xy), bool)
        for poly, values in self.regions:
            inside = shapely.contains_xy(poly, xy[:, 0], xy[:, 1])
            if (inside & taken).any():
                raise LetRas("Manning's n calibration regions overlap at changed cells or faces; not supported yet")
            taken |= inside
            n = self.look_up(ids, values)
            out = np.where(inside & np.isfinite(n), n, out)
        out = np.where(np.isfinite(out), out, rest).astype(np.float32)
        self._no_zero(ids, out)
        return out

    def _no_zero(self, ids, n):
        if (n <= 0).any():
            names = {self.names.get(int(i), "no land cover") for i in np.unique(ids[(n <= 0) & np.isfinite(ids)])}
            raise LetRas(f"Manning's n is zero at changed cells or faces ({', '.join(sorted(names))})")

    def _parts(self, ring):
        """[(polygon, its land cover or None for the raster's, its region's {name: n})] of a cell."""
        whole = shapely.Polygon(ring)
        parts = [(whole, None, {})]
        for k, shapes in ((1, self.drawn), (2, self.regions)):
            for poly, value in shapes:
                if not shapely.intersects(poly, whole):
                    continue
                new = []
                for p in parts:
                    inside = shapely.intersection(p[0], poly)
                    if inside.area <= 1e-9 * p[0].area:
                        new.append(p)
                        continue
                    if p[k] not in (None, {}):
                        raise LetRas("Land cover polygons or calibration regions overlap at changed cells; "
                                     "not supported yet")
                    new.append((inside, value, p[2]) if k == 1 else (inside, p[1], value))
                    outside = shapely.difference(p[0], poly)
                    if outside.area > 1e-9 * p[0].area:
                        new.append((outside, *p[1:]))
                parts = [(shapely.MultiPolygon([q for q in shapely.get_parts(g) if q.geom_type == "Polygon"]), *r)
                         for g, *r in new]
        return parts

    def cell(self, ring, rest, zero_ok=False):
        """(average over the cell's area, land cover with the largest share, NaN if none)."""
        r, ids, area, value = self.raster, [], [], []
        for shape, drawn, region in self._parts(ring):
            if drawn is not None:
                i, a = np.array([float(drawn)]), np.array([shape.area])
            else:
                x1, y1, x2, y2 = shape.bounds
                c0, c1 = int(np.floor((x1 - r.x0) / r.dx)), int(np.ceil((x2 - r.x0) / r.dx))
                r0, r1 = int(np.floor((y2 - r.y0) / r.dy)), int(np.ceil((y1 - r.y0) / r.dy))
                i, a = r.read(c0, r0, c1, r1), 0
                for q in shapely.get_parts(shape):
                    for sign, line in [(1, q.exterior), *((-1, h) for h in q.interiors)]:
                        p = (shapely.get_coordinates(line)[:-1] - [r.x0, r.y0]) / [r.dx, r.dy] - [c0, r0]
                        a = a + sign * covered(p, i.shape)
                i, a = i.ravel(), a.ravel() * abs(r.dx * r.dy)
            v, n = self.look_up(i, self.values), self.look_up(i, region)
            v = np.where(np.isfinite(n), n, v)
            ids.append(i), area.append(a), value.append(np.where(np.isfinite(v), v, rest))
        ids, area, value = np.concatenate(ids), np.concatenate(area), np.concatenate(value)
        real = area > 1e-6 * area.sum()     # no slivers between outlines that nearly coincide
        ids, area, value = ids[real], area[real], value[real]
        if not zero_ok:
            self._no_zero(ids, value)
        kinds, k = np.unique(ids, return_inverse=True)
        return float((value * area).sum() / area.sum()), float(kinds[np.bincount(k, area).argmax()])

    def learn(self, xy, stored):
        """Class numbers of the drawn polygons, from the base's saved class at points xy. The raster's
        own classes keep their raster value."""
        named = {name: i for i, name in self.names.items() if i >= 0}
        for poly, i in self.drawn:
            seen = stored[shapely.contains_xy(poly, xy[:, 0], xy[:, 1])]
            if self.names[i] in named:
                self.codes[i] = named[self.names[i]]
            elif len(seen):
                self.codes[i] = named[self.names[i]] = int(np.bincount(seen).argmax())

    def classes(self, ids):
        """Class numbers as saved in the geometry file; 0 where there is no land cover."""
        ids = np.nan_to_num(np.asarray(ids, float)).astype(int)
        lost = {self.names[i] for i in np.unique(ids[ids < 0]).tolist() if i not in self.codes}
        if lost:
            raise LetRas(f"No class number in the base for land cover polygons {', '.join(sorted(lost))}")
        return np.array([self.codes.get(i, i) for i in ids.tolist()], np.int32)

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

    def look_up(self, ids, values):
        out = np.full(len(ids), np.nan)
        for i in np.unique(ids[np.isfinite(ids)]):
            out[ids == i] = values.get(self.names.get(int(i)), np.nan)
        return out


def for_area(geom, area):
    """The area's land cover, or None if it uses one n. A mesh without tables does not name
    its land cover yet; the geometry does."""
    name = area.attrs.get("Land Cover Filename") or geom.attrs.get("Land Cover Filename")
    return LandCover(*geom_io.read_land_cover(geom, name)) if name else None


def impervious(geom, area, old, related):
    """Percent impervious layer, or None if the base area (old) was made without one."""
    if geom_io.IMPERVIOUS_SETS[0] not in related:
        return None
    layer = LandCover(*geom_io.read_land_cover(geom, old.attrs[geom_io.IMPERVIOUS + " Filename"], "Percent Impervious"))
    xy, ends = old.data["FacePoints Coordinate"], old.data["Faces FacePoint Indexes"]
    layer.learn(xy[ends].mean(1), related[geom_io.IMPERVIOUS_SETS[2]])
    return layer
