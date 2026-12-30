"""What changed: which cells, faces and structures need new tables, compared with a base
geometry whose tables are complete. Reads only; computes no tables.

Items are matched by location, not index, because an edit renumbers the mesh.

  unchanged    same shape and same inputs as in the base; a face may be drawn the other way round
  new shape    no cell or face with this outline in the base
  inputs       terrain, land cover or table settings differ, which affects the whole area
  no table     the base has the item but no complete table for it
"""
from dataclasses import dataclass, field

import numpy as np

from . import geom_io
from .checks import FAIL, made_from

NO_FACE = -2
MATCH_DIGITS = 3        # decimals of a coordinate used to match locations


@dataclass
class AreaChange:
    cells: np.ndarray       # label per cell
    faces: np.ndarray
    cell_was: np.ndarray    # index in the base, -1 if none
    face_was: np.ndarray
    turned: np.ndarray      # True for faces drawn the other way round than in the base
    reasons: list = field(default_factory=list)     # whole-area input differences


def compare(geom, area, base):
    old = next((b for b in base.areas if b.name == area.name), None)
    cells = np.full(area.n_cells, "new shape", object)
    faces = np.full(area.n_faces, "new shape", object)
    cell_was, face_was = np.full(area.n_cells, -1), np.full(area.n_faces, -1)
    turned = np.full(area.n_faces, -1)
    if old is None:
        return AreaChange(cells, faces, cell_was, face_was, turned >= 0, ["2D area is not in the base"])
    reasons = _area_inputs(geom, area, old) + _overrides(geom, base)
    same = "inputs" if reasons else "unchanged"

    was, now, back = _face_keys(old, area)
    face_was, turned = _find(was, now), _find(was, back)
    turned[face_was >= 0] = -1
    face_was = np.maximum(face_was, turned)
    hit = face_was >= 0
    faces[hit] = same
    faces[hit] = np.where(old.face_ok[face_was[hit]], faces[hit], "no table")

    # a cell is the same when all of its faces are, whichever way they are drawn
    a, b = _cell_faces(old, np.arange(old.n_faces)), _cell_faces(area, face_was)
    wide = max(a.shape[1], b.shape[1])
    a, b = (np.pad(x, ((0, 0), (0, wide - x.shape[1])), constant_values=NO_FACE) for x in (a, b))
    known = (b != -1).all(1)
    _, ids = np.unique(np.ascontiguousarray(np.vstack([a, b])).view(f"V{8 * wide}").ravel(), return_inverse=True)
    cell_was[known] = _find(ids[:len(a)], ids[len(a):][known])
    hit = cell_was >= 0
    cells[hit] = np.where(old.cell_ok[cell_was[hit]], same, "no table")
    return AreaChange(cells, faces, cell_was, face_was, turned >= 0, reasons)


def structures(geom, base):
    """(name, why) for structures that are new or were edited since the base."""
    old = {s.name: s for s in base.structures}
    out = []
    for s in geom.structures:
        if s.name not in old:
            out.append((s.name, "new"))
        elif (s.edited != old[s.name].edited or not np.array_equal(s.line, old[s.name].line)
              or not _same(s.inputs, old[s.name].inputs)):
            out.append((s.name, "edited"))
    return out


def _same(a, b):
    def eq(x, y):
        x, y = np.asarray(x), np.asarray(y)
        return np.array_equal(x, y, equal_nan=x.dtype.kind == "f" and y.dtype.kind == "f")
    return a.keys() == b.keys() and all(eq(a[k], b[k]) for k in a)


def _find(keys, wanted):
    """Index in keys of each wanted one, -1 if absent."""
    order = np.argsort(keys, kind="stable")
    at = np.minimum(np.searchsorted(keys[order], wanted), len(keys) - 1)
    return np.where(keys[order][at] == wanted, order[at], -1)


def _face_keys(old, new):
    """One number per face for its line of points: old faces, new faces, new faces reversed."""
    pts = [np.round(a.data["FacePoints Coordinate"], MATCH_DIGITS) for a in (old, new)]
    _, ids = np.unique(np.concatenate([p[:, 0] + 1j * p[:, 1] for p in pts]), return_inverse=True)
    n, bends = len(ids), {(): 0}

    def bend_ids(a):
        """Number of the points between the ends of each face, forward and reversed."""
        info, vals = a.data["Faces Perimeter Info"], a.data["Faces Perimeter Values"]
        out = np.zeros((2, a.n_faces), np.int64)
        if info is not None and vals is not None:
            for i in np.flatnonzero(info[:, 1] > 0).tolist():
                s, c = info[i]
                line = [tuple(p) for p in np.round(vals[s:s + c], MATCH_DIGITS).tolist()]
                out[:, i] = [bends.setdefault(tuple(x), len(bends)) for x in (line, line[::-1])]
        return out

    (b_old, _), (b_new, b_back) = bend_ids(old), bend_ids(new)
    p, q = ids[old.data["Faces FacePoint Indexes"]].T.astype(np.int64)
    r, s = ids[len(pts[0]) + new.data["Faces FacePoint Indexes"]].T.astype(np.int64)
    m = len(bends)
    return (p * n + q) * m + b_old, (r * n + s) * m + b_new, (s * n + r) * m + b_back


def _cell_faces(a, ids):
    """Sorted faces of each real cell, numbered by ids; short rows are filled with NO_FACE."""
    info, vals = a.data["Cells Face and Orientation Info"], a.data["Cells Face and Orientation Values"]
    start, count = info[:a.n_cells].T
    k = np.arange(count.max())
    has = k < count[:, None]
    out = np.full(has.shape, NO_FACE, np.int64)
    out[has] = ids[vals[(start[:, None] + k)[has], 0]]
    return np.sort(out, axis=1)


def _overrides(geom, base):
    """Manning's n, infiltration and percent impervious values and regions set in the geometry."""
    now, was = (geom_io.land_overrides(g.path) for g in (geom, base))
    return [f"{k} differs" for k in sorted(now.keys() | was.keys()) if now.get(k) != was.get(k)]


def _area_inputs(geom, area, old):
    """Inputs now that differ from what the base tables were made from."""
    return [detail for result, detail in made_from(geom, area, old.attrs) if result == FAIL]
