"""Ground elevations from the terrain's rasters. Read-only.

Where rasters overlap, the highest priority one with data is used. Channel
modifications that lower the ground are applied. Other modifications and the stitching between
rasters are not; not_applied() finds the cells and faces they touch. Elevations are used as stored.
"""
import numpy as np
import rasterio
import shapely
from rasterio.windows import Window

from . import geom_io
from .geom_io import LetRas


TILE = 1024         # pixels; the raster is read and kept in square tiles of this size
KEEP = 16           # tiles held in memory per raster


class Raster:
    def __init__(self, path):
        self.src = rasterio.open(path)
        t = self.src.transform
        if t.b or t.d:
            raise LetRas(f"Rotated terrain rasters are not supported: {path}")
        self.tiles = {}
        self.x0, self.y0, self.dx, self.dy = t.c, t.f, t.a, t.e     # dy is negative

    def _tile(self, i, j):
        t = self.tiles.pop((i, j), None)
        if t is None:
            win = Window(j * TILE, i * TILE, min(TILE, self.src.width - j * TILE),
                         min(TILE, self.src.height - i * TILE))
            z = self.src.read(1, window=win, masked=True)
            t = z.astype(float).filled(np.nan)
            if len(self.tiles) >= KEEP:
                del self.tiles[next(iter(self.tiles))]      # least recently used
        self.tiles[i, j] = t
        return t

    def read(self, c0, r0, c1, r1):
        """Pixels c0..c1-1, r0..r1-1; NaN for no data and outside the raster."""
        out = np.full((r1 - r0, c1 - c0), np.nan)
        a, b = max(c0, 0), min(c1, self.src.width)
        c, d = max(r0, 0), min(r1, self.src.height)
        if a < b and c < d:
            for i in range(c // TILE, (d - 1) // TILE + 1):
                for j in range(a // TILE, (b - 1) // TILE + 1):
                    y, x = i * TILE, j * TILE
                    u, v, p, q = max(c, y), min(d, y + TILE), max(a, x), min(b, x + TILE)
                    out[u - r0:v - r0, p - c0:q - c0] = self._tile(i, j)[u - y:v - y, p - x:q - x]
        return out

    def at(self, x, y):
        """Value of the pixel holding each point; NaN for no data and outside the raster."""
        c = np.floor((x - self.x0) / self.dx).astype(int)
        r = np.floor((y - self.y0) / self.dy).astype(int)
        out = np.full(len(c), np.nan)
        ok = (c >= 0) & (c < self.src.width) & (r >= 0) & (r < self.src.height)
        for i, j in np.unique(np.column_stack([r[ok] // TILE, c[ok] // TILE]), axis=0).tolist():
            k = ok & (r // TILE == i) & (c // TILE == j)
            out[k] = self._tile(i, j)[r[k] - i * TILE, c[k] - j * TILE]
        return out


class Terrain:
    def __init__(self, paths, channels=()):
        self.source = paths, channels
        self.channels = channels        # (line, reach, half width, side slope, stations, elevations)
        self.rasters = [Raster(p) for p in paths]       # highest priority first
        self.pixel = abs(self.rasters[0].dx * self.rasters[0].dy)       # area of one pixel

    def _pixels(self, x1, y1, x2, y2, pad=0):
        """(raster, first column, first row, elevations) covering a box, on the grid of the
        highest priority raster with data there; its gaps are filled from the next ones."""
        for k, s in enumerate(self.rasters):
            c0, c1 = int(np.floor((x1 - s.x0) / s.dx)) - pad, int(np.ceil((x2 - s.x0) / s.dx)) + pad
            r0, r1 = int(np.floor((y2 - s.y0) / s.dy)) - pad, int(np.ceil((y1 - s.y0) / s.dy)) + pad
            z = s.read(c0, r0, c1, r1)
            if np.isnan(z).all():
                continue
            for low in self.rasters[k + 1:]:
                r, c = np.nonzero(np.isnan(z))
                if not len(r):
                    break
                z[r, c] = low.at(s.x0 + (c0 + c + 0.5) * s.dx, s.y0 + (r0 + r + 0.5) * s.dy)
            self._cut_channels(s, c0, r0, z)
            return s, c0, r0, z
        return None

    def _cut_channels(self, s, c0, r0, z):
        """Lower the pixels to each channel: its bottom width at the profile elevation, then side
        slopes (horizontal per vertical) up to its reach."""
        x, y = s.x0 + (c0 + np.arange(z.shape[1]) + 0.5) * s.dx, s.y0 + (r0 + np.arange(z.shape[0]) + 0.5) * s.dy
        for line, reach, half, slope, sta, elev in self.channels:
            if not shapely.dwithin(line, shapely.box(x[0], y[-1], x[-1], y[0]), reach):
                continue
            p = shapely.points(*np.meshgrid(x, y))
            d = shapely.distance(line, p)
            near = d <= reach
            along = shapely.line_locate_point(line, p[near])
            cut = np.interp(along, sta, elev) + np.maximum(d[near] - half, 0) / slope
            z[near] = np.fmin(z[near], np.where(np.isnan(z[near]), np.nan, cut))

    def cell_pixels(self, ring):
        """(elevation, area) of every pixel in the cell; pixels on the edge count only the
        part inside. None where the terrain does not cover the cell."""
        got = self._pixels(*ring.min(0), *ring.max(0))
        if got is None:
            return None
        s, c0, r0, z = got
        a = covered((ring - [s.x0, s.y0]) / [s.dx, s.dy] - [c0, r0], z.shape) * abs(s.dx * s.dy)
        wet = a > 0
        z, a = z[wet], a[wet]
        return None if np.isnan(z).any() else (z, a)

    def profile(self, line):
        """(station, elevation) along a line, interpolated between pixel centers, with a
        point at every line of pixel centers crossed. None where there is no terrain."""
        got = self._pixels(*line.min(0), *line.max(0), pad=2)
        if got is None:
            return None
        s, c0, r0, z = got
        g = (line - [s.x0, s.y0]) / [s.dx, s.dy] - 0.5      # in pixel centers
        pts, sta, at = [g[:1]], [np.zeros(1)], 0.0
        for a, b, length in zip(g[:-1], g[1:], np.hypot(*np.diff(line, axis=0).T)):
            t = [np.array([1.0])]
            for k in (0, 1):
                if abs(b[k] - a[k]) > 1e-9:
                    lo, hi = sorted((a[k], b[k]))
                    t.append((np.arange(np.ceil(lo), np.floor(hi) + 1) - a[k]) / (b[k] - a[k]))
            t = np.unique(np.concatenate(t))
            t = t[(t > 1e-9) & (t <= 1)]
            pts.append(a + t[:, None] * (b - a))
            sta.append(at + t * length)
            at += length
        g, sta = np.vstack(pts), np.concatenate(sta)
        i = np.floor(g).astype(int)
        fx, fy = (g - i).T
        c, r = (i - [c0, r0]).T
        out = ((z[r, c] * (1 - fx) + z[r, c + 1] * fx) * (1 - fy)
               + (z[r + 1, c] * (1 - fx) + z[r + 1, c + 1] * fx) * fy)
        return None if np.isnan(out).any() else (sta, out)


def covered(ring, shape):
    """Share of each unit pixel inside a closed outline given in pixel units. Exact: every edge
    is cut at the grid lines, and each piece adds the area to its right in its row."""
    a, b = ring, np.roll(ring, -1, axis=0)
    d = b - a
    edge, t = [np.arange(len(a))] * 2, [np.zeros(len(a)), np.ones(len(a))]
    for k in (0, 1):
        lo, hi = np.minimum(a[:, k], b[:, k]), np.maximum(a[:, k], b[:, k])
        first = np.floor(lo).astype(int) + 1
        n = np.maximum(np.ceil(hi).astype(int) - first, 0)
        e = np.repeat(np.arange(len(a)), n)
        line = first[e] + np.arange(len(e)) - np.repeat(np.cumsum(n) - n, n)
        edge.append(e)
        t.append((line - a[e, k]) / d[e, k])
    edge, t = np.concatenate(edge), np.concatenate(t)
    order = np.lexsort((t, edge))
    edge, t = edge[order], t[order]
    p = a[edge] + t[:, None] * d[edge]
    same = edge[1:] == edge[:-1]
    p, q = p[:-1][same], p[1:][same]
    mid, dy = (p + q) / 2, q[:, 1] - p[:, 1]
    c = np.clip(np.floor(mid[:, 0]).astype(int), 0, shape[1] - 1)
    r = np.clip(np.floor(mid[:, 1]).astype(int), 0, shape[0] - 1)
    size, at, right = shape[0] * shape[1], r * shape[1] + c, mid[:, 0] - c
    own = np.bincount(at, dy * (1 - right), size).reshape(shape)
    rest = np.bincount(at, dy, size).reshape(shape)
    out = np.abs(own + np.cumsum(rest, 1) - rest)
    out[out < 1e-9] = 0         # rounding left over outside the outline
    return out


def not_applied(geom, shapes, cells, faces):
    """Names of the terrain modifications, or 'raster seams', that touch any of these cells or faces."""
    items = [shapely.Polygon(shapes.ring(i)) for i in cells] + [shapely.LineString(shapes.line(i)) for i in faces]
    mods, seams = geom_io.terrain_changes(geom)
    if not items or not (mods or len(seams)):
        return []
    tree = shapely.STRtree(items)
    out = [name for name, shape, reach, channel in mods
           if channel is None and len(tree.query(shape, "dwithin", reach))]
    if len(seams):
        x1, y1, x2, y2 = tree.geometries[0].bounds if len(items) == 1 else shapely.total_bounds(items)
        near = seams[((seams >= [x1, y1]) & (seams <= [x2, y2])).all(1)]
        if len(near) and len(tree.query(shapely.points(near), "intersects")[0]):
            out.append("raster seams")
    return out


def for_geometry(geom):
    channels = [(shape, reach, *channel) for _, shape, reach, channel in geom_io.terrain_changes(geom)[0] if channel]
    return Terrain(geom_io.terrain_rasters(geom), channels)
