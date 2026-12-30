"""Full set of table arrays for a 2D area: unchanged items copied from the base geometry,
changed ones from tables_2d. No file access here; geom_io.write_tables does the writing."""
import numpy as np

from .changes import MATCH_DIGITS
from .geom_io import IMPERVIOUS_SETS, LetRas
from .tables_2d import CELL, FACE

PROFILE = "Faces Profile"


def arrays(area, old, old_extra, change, done):
    """{dataset name: array}. old is the base area; old_extra the base arrays named in
    geom_io.RELATED."""
    missing = [w for w, labels, was, new in (("cells", change.cells, change.cell_was, done.cells),
                                             ("faces", change.faces, change.face_was, done.faces))
               if any(i not in new for i in np.flatnonzero(labels != "unchanged").tolist())]
    if missing or done.no_terrain:
        raise LetRas(f"{area.name}: not every changed {' or '.join(missing) or 'item'} could be computed; "
                         f"nothing saved")
    n_all = len(area.data["Cells FacePoint Indexes"])       # with boundary cells
    n, m = area.n_cells, area.n_faces
    out = {}

    out[FACE + " Info"], out[FACE + " Values"] = _merge(old.data, FACE, change.face_was, done.faces, m, m)
    out["Faces Minimum Elevation"] = out[FACE + " Values"][out[FACE + " Info"][:, 0], 0]
    lows = old_extra["Faces Low Elevation Centroid"]
    out["Faces Low Elevation Centroid"] = np.array(
        [done.lows[i] if i in done.lows else lows[w] for i, w in enumerate(change.face_was.tolist())], np.float32)
    out[PROFILE + " Info"], out[PROFILE + " Values"] = _merge(
        old_extra, PROFILE, change.face_was, done.profiles, m, m)
    _turn(out, np.flatnonzero(change.turned & (change.faces == "unchanged")).tolist())

    info, rows = _merge(old.data, CELL, change.cell_was, done.cells, n, n_all)
    first = rows[info[:n, 0], 0]
    lowest = first.copy()
    for side in area.data["Faces Cell Indexes"].T:          # a cell reaches down to its lowest face
        real = (side >= 0) & (side < n)
        np.minimum.at(lowest, side[real], out["Faces Minimum Elevation"][real])
    size = old.data["Cells Surface Area"]
    size = np.array([done.areas[i] if i in done.areas else size[w] for i, w in enumerate(change.cell_was.tolist())],
                    np.float32)
    least = np.maximum(done.pixel, float(area.settings.get("Cell Min Area Fraction") or 0) * size)
    lowered = np.flatnonzero(lowest < first).tolist()
    for i in sorted({*lowered, *done.cells}):
        t = rows[info[i, 0]:info[i].sum()]
        t[0, 0] = lowest[i]
        t[:, 1] = np.maximum(t[:, 1], min(least[i], size[i]) * (t[:, 0] - lowest[i]))    # no sliver at the bottom
    out[CELL + " Info"], out[CELL + " Values"] = info, rows
    out["Cells Minimum Elevation"] = _fill(lowest, n_all, np.nan)
    out["Cells Surface Area"] = _fill(size, n_all, 0)
    rough = old.data["Cells Center Manning's n"]
    out["Cells Center Manning's n"] = np.array(
        [done.cell_n[i] if i in done.cell_n else rough[change.cell_was[i]] for i in range(n_all)], np.float32)
    if IMPERVIOUS_SETS[0] in old_extra:
        for k, new, was in zip(IMPERVIOUS_SETS, (done.impervious, done.cell_class, done.face_class),
                               (change.cell_was[:n], change.cell_was[:n], change.face_was)):
            out[k] = np.array([new[i] if i in new else old_extra[k][w] for i, w in enumerate(was.tolist())],
                              old_extra[k].dtype)
    out["FacePoints Elevation"] = _point_elevations(area, old, old_extra["FacePoints Elevation"], done)
    return out


def _turn(out, faces):
    """Copied faces that start from the other end: stations count from there. Area, perimeter
    and n by water level stay the same."""
    info, vals = out[PROFILE + " Info"], out[PROFILE + " Values"]
    for i in faces:
        rows = slice(info[i, 0], info[i].sum())
        length = vals[rows][-1, 0]
        vals[rows] = np.column_stack([length - vals[rows][::-1, 0], vals[rows][::-1, 1]])
        out["Faces Low Elevation Centroid"][i] = length - out["Faces Low Elevation Centroid"][i]


def _merge(old, key, was, new, n, n_all):
    """(start and count per item, all rows): new rows where computed, else the base's. Items
    past n have no rows. Unchanged neighbors are copied as one block."""
    info, vals = old[key + " Info"], old[key + " Values"]
    was = was[:n].copy()
    was[list(new)] = -1
    count = np.zeros(n_all, np.int32)
    count[:n] = np.where(was >= 0, info[was, 1], 0)
    count[list(new)] = [len(t) for t in new.values()]
    start = np.concatenate([[0], np.cumsum(count)[:-1]]).astype(np.int32)
    out = np.empty((int(count.sum()), vals.shape[1]), np.float32)
    first, last = info[was, 0], info[was].sum(1)        # rows in the base
    cut = np.flatnonzero((was[1:] < 0) | (was[:-1] < 0) | (first[1:] != last[:-1])) + 1
    for i, j in zip([0, *cut.tolist()], [*cut.tolist(), n]):
        if was[i] >= 0:
            out[start[i]:start[j - 1] + count[j - 1]] = vals[first[i]:last[j - 1]]
    for i, t in new.items():
        out[start[i]:start[i] + count[i]] = t
    return np.column_stack([start, count]), out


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
        raise LetRas(f"{area.name}: {int(np.isnan(z).sum())} face points have no elevation; nothing saved")
    return z
