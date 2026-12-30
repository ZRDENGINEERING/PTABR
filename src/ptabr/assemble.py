"""Full set of table arrays for a 2D area: unchanged items copied from the base geometry,
changed ones from tables_2d. No file access here; geom_io.write_tables does the writing."""
import numpy as np

from .changes import MATCH_DIGITS
from .tables_2d import CELL, FACE

PROFILE = "Faces Profile"


def arrays(area, old, old_extra, change, done):
    """{dataset name: array}. old is the base area; old_extra the base arrays named in
    geom_io.RELATED."""
    missing = [w for w, labels, was, new in (("cells", change.cells, change.cell_was, done.cells),
                                             ("faces", change.faces, change.face_was, done.faces))
               if any(i not in new for i in np.flatnonzero(labels != "unchanged").tolist())]
    if missing or done.no_terrain:
        raise SystemExit(f"{area.name}: not every changed {' or '.join(missing) or 'item'} could be computed; "
                         f"nothing saved")
    n_all = len(area.data["Cells FacePoint Indexes"])       # with boundary cells
    n, m = area.n_cells, area.n_faces
    out = {}

    faces = _pick(old.data, FACE, change.face_was, done.faces, m)
    out[FACE + " Info"], out[FACE + " Values"] = _pack(faces, m)
    out["Faces Minimum Elevation"] = np.array([t[0, 0] for t in faces], np.float32)
    lows = old_extra["Faces Low Elevation Centroid"]
    out["Faces Low Elevation Centroid"] = np.array(
        [done.lows[i] if i in done.lows else lows[w] for i, w in enumerate(change.face_was.tolist())], np.float32)
    out[PROFILE + " Info"], out[PROFILE + " Values"] = _pack(
        _pick(old_extra, PROFILE, change.face_was, done.profiles, m), m)

    cells = _pick(old.data, CELL, change.cell_was, done.cells, n)
    lowest = np.array([t[0, 0] for t in cells], np.float32)
    for side in area.data["Faces Cell Indexes"].T:          # a cell reaches down to its lowest face
        real = (side >= 0) & (side < n)
        np.minimum.at(lowest, side[real], out["Faces Minimum Elevation"][real])
    size = old.data["Cells Surface Area"]
    size = np.array([done.areas[i] if i in done.areas else size[w] for i, w in enumerate(change.cell_was.tolist())],
                    np.float32)
    lowered = np.flatnonzero(lowest < [t[0, 0] for t in cells]).tolist()
    for i in sorted({*lowered, *done.cells}):
        t = cells[i] = cells[i].copy()
        t[0, 0] = lowest[i]
        t[:, 1] = np.maximum(t[:, 1], min(done.pixel, size[i]) * (t[:, 0] - lowest[i]))    # no sliver at the bottom
    out[CELL + " Info"], out[CELL + " Values"] = _pack(cells, n_all)
    out["Cells Minimum Elevation"] = _fill(lowest, n_all, np.nan)
    out["Cells Surface Area"] = _fill(size, n_all, 0)
    rough = old.data["Cells Center Manning's n"]
    out["Cells Center Manning's n"] = np.array(
        [done.cell_n[i] if i in done.cell_n else rough[change.cell_was[i]] for i in range(n_all)], np.float32)
    out["FacePoints Elevation"] = _point_elevations(area, old, old_extra["FacePoints Elevation"], done)
    return out


def _pick(old, key, was, new, n):
    """Rows of each item: the new ones if computed, else the base's."""
    info, vals = old[key + " Info"], old[key + " Values"]
    out = []
    for i, w in enumerate(was[:n].tolist()):
        if i in new:
            out.append(np.asarray(new[i], np.float32))
        else:
            s, c = info[w]
            out.append(vals[s:s + c])
    return out


def _pack(tables, n):
    """(start and count per item, all rows). Items past the end have no rows."""
    count = np.zeros(n, np.int32)
    count[:len(tables)] = [len(t) for t in tables]
    start = np.concatenate([[0], np.cumsum(count)[:-1]]).astype(np.int32)
    return np.column_stack([start, count]), np.vstack(tables).astype(np.float32)


def _fill(values, n, rest):
    out = np.full(n, rest, np.float32)
    out[:len(values)] = values
    return out


def _point_elevations(area, old, old_z, done):
    """Face point elevations: matched by location, else the end of a computed face profile."""
    key = lambda a: [tuple(p) for p in np.round(a.data["FacePoints Coordinate"], MATCH_DIGITS).tolist()]
    known = dict(zip(key(old), old_z.tolist()))
    z = np.array([known.get(k, np.nan) for k in key(area)], np.float32)
    ends = area.data["Faces FacePoint Indexes"]
    for i, prof in done.profiles.items():
        for p, e in zip(ends[i], (prof[0, 1], prof[-1, 1])):
            if np.isnan(z[p]):
                z[p] = e
    if np.isnan(z).any():
        raise SystemExit(f"{area.name}: {int(np.isnan(z).sum())} face points have no elevation; nothing saved")
    return z
