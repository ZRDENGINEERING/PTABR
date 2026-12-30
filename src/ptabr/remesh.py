"""Brings the mesh up to date with edited breaklines and points, so HEC-RAS does not build
it, and all its tables, again. The points and cells come from MESHR, a separate tool; here is
only what to change.

An edit is one the points do not follow yet: the breakline differs from the reference, and
the points beside it do not. References: the state PTABR saved after its last mesh step
(<geometry>_mesh.npz in the output folder; needed when the same line is edited twice), and
BASE. Edits MESHR cannot mesh, such as at a structure, are left to HEC-RAS, which builds the
mesh from the new points during the run."""

import json
import sys
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import shapely

from . import geom_io


def _meshr(s):
    """MESHR's src folder: MESHR_DIR, else beside this repo. False if it is not there."""
    given = s.get("MESHR_DIR")
    src = Path(given) if given else Path(__file__).resolve().parents[3] / "MESHR" / "src"
    if not (src / "mesh" / "patch.py").is_file():
        if given:
            raise SystemExit(f"MESHR not found: {src}; set MESHR_DIR to its src folder")
        return False
    if str(src) not in sys.path:
        sys.path.append(str(src))
    return True


def update(s, paths, geom):
    """True if the geometry files were changed."""
    if not s.get("BASE"):
        return False
    base_path = geom_io.geometry_path(paths.prj, s["BASE"])
    if base_path == geom.path:
        return False
    if not _meshr(s):
        print("  MESHR not found, so breakline and point edits are not checked. Set MESHR_DIR to its src folder.")
        return False
    return any([_area(paths, geom, a, base_path) for a in geom.areas])


def _area(paths, geom, area, base_path):
    from core import ras_mesh
    from core.ras_geom import RasGeom
    from mesh import patch

    t = perf_counter()
    g = RasGeom(geom.path.with_suffix(""), area.name)
    poly = shapely.Polygon(g.perimeter)
    lines = [b for b in g.breaklines if g._in_area(b["xy"])]
    regions = [r for r in g.regions if g._in_area(np.asarray(r["xy"]))]
    default = float(area.settings.get("Spacing dx") or 0) or float(np.sqrt(poly.area / max(len(g.points), 1)))
    saved = paths.out_dir / f"{geom.path.name[:-4]}_{area.name}_mesh.npz"
    points, moved = g.points, []
    for ref_points, ref_lines in _references(saved, base_path, area.name, RasGeom):
        points, done = patch.move_points(points, ref_lines, lines, default, poly, ref_points)
        moved += done
    for name, out, new, fill in moved:
        print(f"  {area.name}: breakline {name} changed, {out} points removed, {new} added along it"
              + (f" and {fill} to fill holes" if fill else ""))

    current = geom_io.mesh_current(area)
    if not moved and current is not False:
        _remember(saved, points, lines)
        return False
    mesh, why = None, ""
    try:
        with h5py.File(geom.path, "r") as h:
            group = h[geom_io.AREAS][area.name]
            old = ras_mesh.read(group, _real_cells(group))
            at = h.get("Geometry/Structures")
            follow = [at["Centerline Points"][i:i + n] for i, n in at["Centerline Info"][()][:, :2]] \
                if at is not None and "Centerline Info" in at else []
        if not ras_mesh.fits(old, g.perimeter):
            raise ras_mesh.MeshError("the perimeter changed")
        keep = shapely.MultiLineString([x for x in follow if len(x) > 1])
        mesh, cells, points, split = patch.update(old, points, g.perimeter, g.min_face_ratio, keep)
    except ras_mesh.MeshError as e:
        why = str(e)
        try:
            points, split, left = patch.fit_sides(points, g.perimeter, g.min_face_ratio)
        except ras_mesh.MeshError as e2:
            raise SystemExit(f"{area.name}: nothing written. {why}; {e2}")
        if left:
            raise SystemExit(f"{area.name}: nothing written. {why}, and {left} cells would have more than "
                             f"{ras_mesh.MAX_SIDES} sides, which HEC-RAS does not accept")
    g.write(g.g, points, lines, regions, mesh=mesh)
    _remember(saved, points, lines)
    if mesh is None:
        print(f"  {area.name}: mesh left to HEC-RAS: {why}")
    else:
        print(f"  {area.name}: mesh updated, {len(cells):,} of {len(points):,} cells built again"
              + (f", {split} split to stay within {ras_mesh.MAX_SIDES} sides" if split else "")
              + f", {perf_counter() - t:.1f} s")
    return True


def _real_cells(group):
    """Cells of the stored mesh without its boundary cells, one per face on the perimeter.
    The Cell Count beside it belongs to the points, which may be newer."""
    n = len(group["Cells Center Coordinate"])
    corners = group["Cells FacePoint Indexes"][()]
    return n - int(((corners >= 0).sum(1) == 2).sum())


def _references(saved, base_path, name, RasGeom):
    """(points, breaklines that fit them), newest first."""
    out = []
    if saved.is_file():
        with np.load(saved) as f:
            lines = json.loads(str(f["lines"]))
            out.append((f["points"], [{**b, "xy": np.array(b["xy"])} for b in lines]))
    b = RasGeom(base_path.with_suffix(""), name)
    return out + [(b.points, [x for x in b.breaklines if b._in_area(x["xy"])])]


def _remember(saved, points, lines):
    text = json.dumps([{"name": b["name"], "near": b["near"], "xy": np.asarray(b["xy"]).tolist()} for b in lines])
    if saved.is_file():
        with np.load(saved) as f:
            if str(f["lines"]) == text and np.array_equal(f["points"], points):
                return
    saved.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(saved, points=points, lines=np.array(text))
