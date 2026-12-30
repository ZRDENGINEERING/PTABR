"""What changed: which cells, faces and structures need new tables, compared with a base
geometry whose tables are complete. Reads only; computes no tables.

Items are matched by location, not index, because an edit renumbers the mesh.

  unchanged    same shape and same inputs as in the base
  new shape    no cell or face with this outline in the base
  direction    same face, drawn the other way round, so its table starts from the other end
  inputs       terrain, land cover or table settings differ, which affects the whole area
  no table     the base has the item but no complete table for it
"""
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from . import geom_io
from .checks import DATE_TOL_S, FILES, SETTINGS, input_path

MATCH_DIGITS = 3        # decimals of a coordinate used to match locations


@dataclass
class AreaChange:
    cells: np.ndarray       # label per cell
    faces: np.ndarray
    cell_was: np.ndarray    # index in the base, -1 if none
    face_was: np.ndarray
    reasons: list = field(default_factory=list)     # whole-area input differences


def compare(geom, area, base):
    old = next((b for b in base.areas if b.name == area.name), None)
    cells = np.full(area.n_cells, "new shape", object)
    faces = np.full(area.n_faces, "new shape", object)
    cell_was, face_was = np.full(area.n_cells, -1), np.full(area.n_faces, -1)
    if old is None:
        return AreaChange(cells, faces, cell_was, face_was, ["2D area is not in the base"])
    reasons = _area_inputs(geom, area, old) + _overrides(geom, base)
    same = "inputs" if reasons else "unchanged"

    lines = {k: i for i, k in enumerate(_face_lines(old))}
    for i, k in enumerate(_face_lines(area)):
        j, label = lines.get(k), same
        if j is None:
            j, label = lines.get(k[::-1]), "direction"
        if j is not None:
            face_was[i] = j
            faces[i] = label if old.face_ok[j] else "no table"

    # a cell is the same when all of its faces are, whichever way they are drawn
    outlines = {k: i for i, k in enumerate(_cell_faces(old, np.arange(old.n_faces)))}
    for i, k in enumerate(_cell_faces(area, face_was)):
        j = None if -1 in k else outlines.get(k)
        if j is not None:
            cell_was[i] = j
            cells[i] = same if old.cell_ok[j] else "no table"
    return AreaChange(cells, faces, cell_was, face_was, reasons)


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


def _face_lines(a):
    """Each face as a tuple of points, from its first face point to its second."""
    d = a.data
    xy = [tuple(p) for p in np.round(d["FacePoints Coordinate"], MATCH_DIGITS).tolist()]
    info, bends = d["Faces Perimeter Info"], d["Faces Perimeter Values"]
    bends = None if bends is None else [tuple(p) for p in np.round(bends, MATCH_DIGITS).tolist()]
    out = []
    for i, (p, q) in enumerate(d["Faces FacePoint Indexes"].tolist()):
        mid = []
        if info is not None and bends is not None and info[i, 1] > 0:
            mid = bends[info[i, 0]:info[i, 0] + info[i, 1]]
        out.append((xy[p], *mid, xy[q]))
    return out


def _cell_faces(a, ids):
    """Each real cell as the set of its faces, numbered by ids."""
    info, vals = a.data["Cells Face and Orientation Info"], a.data["Cells Face and Orientation Values"]
    f = ids[vals[:, 0]].tolist()
    return [frozenset(f[s:s + c]) for s, c in info[:a.n_cells].tolist()]


def _overrides(geom, base):
    """Manning's n, infiltration and percent impervious values and regions set in the geometry."""
    def plain(v):               # the area name is a label added when tables are computed
        return repr({n: v[n].tolist() for n in v.dtype.names if n != "2D Area Name"} if v.dtype.names else v.tolist())
    now, was = ({k: plain(v) for k, v in geom_io.land_overrides(g).items()} for g in (geom, base))
    return [f"{k} differs" for k in sorted(now.keys() | was.keys()) if now.get(k) != was.get(k)]


def _area_inputs(geom, area, old):
    """Inputs now, against what the base tables were made from."""
    out = []
    for what, (name_key, date_key) in FILES.items():
        now, was = geom.attrs.get(name_key), old.attrs.get(name_key)
        if (now or "") != (was or ""):
            out.append(f"{what}: {was or 'none'} -> {now or 'none'}")
            continue
        saved = geom_io.parse_date(old.attrs.get(date_key))
        path = now and input_path(geom, what, now)
        if not path or not saved:
            continue
        if not path.is_file():
            out.append(f"{what} file not found: {path}")
        elif abs((datetime.fromtimestamp(path.stat().st_mtime) - saved).total_seconds()) > DATE_TOL_S:
            out.append(f"{what} file date changed")
    for saved_key, now_key in SETTINGS.items():
        x, y = old.attrs.get(saved_key), area.settings.get(now_key)
        if x is not None and y is not None and abs(float(x) - float(y)) >= 1e-6:
            out.append(f"{saved_key}: {float(x):g} -> {float(y):g}")
    return out
