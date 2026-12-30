"""Cell and face property tables from the terrain. No file access here.

Method from HEC's published 2D Modeling User's Manual (CPD-68A):
  ch. 1 and 3   cell volume curve from the detailed terrain inside the cell
  ch. 3         each face treated like a cross section: area, wetted perimeter, n
  ch. 3         meaning of the filter tolerances and the conveyance ratio
What the manual leaves open is decided here, not copied from the software:
  - pixels are flat for volumes; ground is interpolated between pixel centers for faces
  - points are dropped with the Douglas-Peucker method (Douglas and Peucker, 1973); a
    tolerance is an error in water level: volume error / wet area, or area error / wet width
  - no wall is added to the wetted perimeter at the ends of a face
  - conveyance points stop being added when they are closer than a quarter of the laminar
    depth: closer ones add many rows and hardly any accuracy
  - a cell is wet over at least one terrain pixel from its lowest point up (applied in
    assemble); a sliver of a pixel at the bottom makes the computed water level run away
  - every table covers at least the laminar (sheet flow) depth, so flat ground has one too
"""

import atexit
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .geom_io import LetRas
from .mesh import Shapes

PARALLEL_OVER = 4000     # cells plus faces; smaller jobs finish sooner in one process
CHUNK = 1000

CELL, FACE = "Cells Volume Elevation", "Faces Area Elevation"


@dataclass
class Computed:
    cells: dict = field(default_factory=dict)       # index -> rows of elevation, volume
    faces: dict = field(default_factory=dict)       # index -> rows of elevation, area, perimeter, n
    no_terrain: list = field(default_factory=list)  # ("cell" or "face", index)
    areas: dict = field(default_factory=dict)       # cell index -> surface area
    profiles: dict = field(default_factory=dict)    # face index -> rows of station, elevation
    lows: dict = field(default_factory=dict)        # face index -> station of its low spot
    cell_n: dict = field(default_factory=dict)      # cell index -> n at its center
    pixel: float = 0.0                              # area of one terrain pixel


def compute(area, change, terrain, land=None):
    """New tables for every cell and face that is not labelled unchanged."""
    if area.settings.get("Multiple Face Mann n") or area.settings.get("Composite LC"):
        raise LetRas(f"{area.name}: several Manning's n values per face are not supported yet")
    shapes, out = Shapes(area), Computed(pixel=terrain.pixel)
    todo = _in_order(shapes, np.flatnonzero(change.cells != "unchanged"),
                     np.flatnonzero(change.faces != "unchanged"))
    face_n = _roughness(area, change, land, shapes, out)
    if len(todo) < PARALLEL_OVER:
        _start(shapes, area.settings, face_n, lambda: terrain, ())
        parts = [_chunk(todo)]
    else:
        chunks = [todo[i:i + CHUNK] for i in range(0, len(todo), CHUNK)]
        cores = min(max((os.cpu_count() or 2) - 2, 1), len(chunks))
        job = shapes, area.settings, face_n, type(terrain), terrain.source
        with ProcessPoolExecutor(cores, initializer=_start, initargs=job) as pool:
            parts = list(pool.map(_chunk, chunks))
    for p in parts:
        for name in ("cells", "faces", "areas", "profiles", "lows"):
            getattr(out, name).update(getattr(p, name))
        out.no_terrain += p.no_terrain
    return out


def _roughness(area, change, land, shapes, out):
    """{face index: n at the middle of its ends} for the changed faces; also fills out.cell_n for
    the changed cells and all boundary cells."""
    n = area.settings["Mann"]
    centers = area.data["Cells Center Coordinate"]
    faces = np.flatnonzero(change.faces != "unchanged")
    cells = np.concatenate([np.flatnonzero(change.cells != "unchanged"), np.arange(area.n_cells, len(centers))])
    at = (lambda xy: land.n_at(xy, n).tolist()) if land else (lambda xy: [n] * len(xy))
    out.cell_n.update(zip(cells.tolist(), at(centers[cells])))
    return dict(zip(faces.tolist(), at(shapes.xy[shapes.ends[faces]].mean(1))))


def _in_order(shapes, cells, faces):
    """("cell" or "face", index), neighbors together so the terrain tiles in memory are reused."""
    xy = np.vstack([shapes.xy[shapes.cells[cells, 0]], shapes.xy[shapes.ends[faces, 0]]])
    if not len(xy):
        return []
    items = [("cell", i) for i in cells.tolist()] + [("face", i) for i in faces.tolist()]
    step = max(np.ptp(xy, axis=0).max() / 30, 1e-9)
    col, row = ((xy - xy.min(0)) // step).T
    return [items[k] for k in np.lexsort((col, row))]


_job = None             # (shapes, settings, n per face, terrain) of the area being computed, in each process


def _start(shapes, settings, face_n, open_terrain, source):
    """Each process opens the rasters itself; open files cannot be shared."""
    global _job
    _job = shapes, settings, face_n, open_terrain(*source)
    atexit.register(_stop)


def _stop():
    """Close the rasters before Python shuts down; closing them during shutdown prints errors."""
    global _job
    _job = None


def _chunk(items):
    (shapes, s, face_n, terrain), out = _job, Computed()
    for what, i in items:
        if what == "cell":
            px = terrain.cell_pixels(shapes.ring(i))
            if px is None:
                out.no_terrain.append((what, i))
                continue
            out.cells[i] = cell_table(*px, s["Cell Vol Tol"], s["Laminar Depth"])
            out.areas[i] = float(px[1].sum())
        else:
            pr = terrain.profile(shapes.line(i))
            if pr is None:
                out.no_terrain.append((what, i))
                continue
            sta, z = thin_profile(*pr, s["Face Profile Tol"])
            sec = Section(sta, z)
            out.faces[i] = face_table(sec, face_n[i], s["Face Area Tol"], s["Face Conv Ratio"], s["Laminar Depth"])
            out.profiles[i] = np.column_stack([sta, z])
            out.lows[i] = low_spot(sta, z, sec)
    return out


def cell_table(z, area, tol, min_depth):
    h, k = np.unique(z, return_inverse=True)
    wet = np.cumsum(np.bincount(k, weights=area))       # area at or below each elevation
    if h[-1] - h[0] < min_depth:
        h, wet = np.append(h, h[0] + min_depth), np.append(wet, wet[-1])
    vol = np.concatenate([[0.0], np.cumsum(wet[:-1] * np.diff(h))])
    keep = simplify(h, vol, wet, tol)
    return np.column_stack([h, vol])[keep]


def thin_profile(sta, z, tol):
    """Profile without the points that change it by less than tol, in the file's precision."""
    keep = simplify(sta, z, np.ones(len(z)), tol)
    return sta[keep], z[keep].astype(np.float32).astype(float)


class Section:
    """Flow area, wetted perimeter and top width of a ground profile. Between two neighboring
    ground elevations width and perimeter change linearly, so area is a quadratic."""

    def __init__(self, sta, z):
        dx, rise = np.diff(sta), np.abs(np.diff(z))
        self.h, k = np.unique(z, return_inverse=True)
        n, gap = len(self.h), np.diff(self.h)
        lo, hi, flat = np.minimum(k[:-1], k[1:]), np.maximum(k[:-1], k[1:]), rise == 0
        up = ~flat

        def linear(length):
            """Value just above each elevation and slope to the next, for lengths per piece."""
            per = length[up] / rise[up]
            slope = np.cumsum(np.bincount(lo[up], per, n) - np.bincount(hi[up], per, n))
            slope[-1] = 0
            step = np.cumsum(np.bincount(lo[flat], length[flat], n))
            return step + np.concatenate([[0], np.cumsum(slope[:-1] * gap)]), slope

        self.w, self.dw = linear(dx)
        self.p, self.dp = linear(np.hypot(dx, rise))
        self.a = np.concatenate([[0], np.cumsum(gap * (self.w[:-1] + self.dw[:-1] * gap / 2))])

    def at(self, x):
        """(area, wetted perimeter, top width) at water levels x."""
        k = np.searchsorted(self.h, x) - 1          # at a flat piece's own level it is still dry
        wet, k = k >= 0, np.maximum(k, 0)
        d = (x - self.h[k]) * wet
        return (self.a[k] + d * (self.w[k] + self.dw[k] * d / 2),
                (self.p[k] + self.dp[k] * d) * wet, (self.w[k] + self.dw[k] * d) * wet)

    def level(self, area):
        """Water level that holds a flow area."""
        k = max(int(np.searchsorted(self.a, area)) - 1, 0)
        c = area - self.a[k]
        return self.h[k] + 2 * c / (self.w[k] + np.sqrt(self.w[k] ** 2 + 2 * self.dw[k] * c))

    def conveyance(self, x, n):
        """Relative conveyance, A R^(2/3) / n; the unit constant cancels in the comparison."""
        a, p, _ = self.at(x)
        return a * np.divide(a, p, out=np.zeros_like(a), where=p > 0) ** (2 / 3) / n


def low_spot(sta, z, sec):
    """Centroid station of the lowest 5% of the flow area below the top of the profile. The 5%
    is stated in the geometry file, in the label of this field."""
    if sec.a[-1] <= 0:
        return float(sta[-1] / 2)
    x = np.linspace(sta[0], sta[-1], 1001)
    d = np.clip(sec.level(0.05 * sec.a[-1]) - np.interp(x, sta, z), 0, None)
    return float((x * d).sum() / d.sum()) if d.sum() > 0 else float(sta[z.argmin()])


def face_table(sec, n, area_tol, conv_ratio, min_depth):
    h = sec.h
    if h[-1] - h[0] < min_depth:
        h = np.append(h, h[0] + min_depth)
    a, _, w = sec.at(h)
    h = h[simplify(h, a, np.maximum(w, 1e-6), area_tol)]
    h = add_conveyance_points(sec, n, h, conv_ratio, max(area_tol, min_depth / 4, 0.001))
    a, p, _ = sec.at(h)
    return np.column_stack([h, a, p, np.full(len(h), float(n))])


def add_conveyance_points(sec, n, h, ratio, min_step):
    """Add a point halfway wherever straight-line conveyance is off by more than ratio."""
    k = sec.conveyance(h, n)
    a, b, ka, kb, new = h[:-1], h[1:], k[:-1], k[1:], [h]
    while len(a):
        m = (a + b) / 2
        far = m - a >= min_step
        a, b, ka, kb, m = a[far], b[far], ka[far], kb[far], m[far]
        km = sec.conveyance(m, n)
        off = np.abs((ka + kb) / 2 - km) > ratio * km
        a, b, ka, kb, m, km = a[off], b[off], ka[off], kb[off], m[off], km[off]
        new.append(m)
        a, b, ka, kb = (np.concatenate(x) for x in ((a, m), (m, b), (ka, km), (km, kb)))
    return np.unique(np.concatenate(new))


def simplify(x, y, scale, tol):
    """Points to keep so that no dropped point is off by more than tol * scale."""
    keep = np.zeros(len(x), bool)
    keep[[0, -1]] = True
    todo = [(0, len(x) - 1)]
    while todo:
        i, j = todo.pop()
        if j - i < 2:
            continue
        m = slice(i + 1, j)
        line = y[i] + (y[j] - y[i]) * (x[m] - x[i]) / (x[j] - x[i])
        err = np.abs(y[m] - line) / scale[m]
        k = int(err.argmax())
        if err[k] > tol:
            k += i + 1
            keep[k] = True
            todo += [(i, k), (k, j)]
    return keep


def difference(mine, ras, col):
    """Largest gap between two curves, read at the same elevations over the range both cover,
    as a share of the RAS value at the top of that range. None if they do not overlap."""
    lo, hi = max(mine[0, 0], ras[0, 0]), min(mine[-1, 0], ras[-1, 0])
    if hi <= lo:
        return None
    h = np.concatenate([mine[:, 0], ras[:, 0], [lo, hi]])
    h = h[(h >= lo) & (h <= hi)]
    a, b = np.interp(h, mine[:, 0], mine[:, col]), np.interp(h, ras[:, 0], ras[:, col])
    top = np.interp(hi, ras[:, 0], ras[:, col])
    return float(np.abs(a - b).max() / top) if top > 0 else None
