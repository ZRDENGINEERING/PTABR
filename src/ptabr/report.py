"""Outputs: Excel sheets and map layers. Rounding is applied here, once, at the write step."""

import geopandas as gpd
import numpy as np
import shapely
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

from . import geom_io, tables_2d
from .mesh import Shapes

FONT = "Aptos Narrow"
SIZE = 10


def rnd(v, step):
    """Round to a step (0.1, 1, ...); a step of 1 or more gives integers."""
    v = np.asarray(v, dtype=float)
    if step >= 1:
        return np.round(v / step) * step
    return np.round(np.round(v / step) * step, 6)


# ---- Excel ------------------------------------------------------------------------------
def write_sheets(path, sheets):
    """sheets: {title: (header, rows)}. Replaces those sheets, keeps any others."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        wb = load_workbook(path)
    else:
        wb = Workbook()
        wb.remove(wb.active)
    for title, (header, rows) in sheets.items():
        at = wb.sheetnames.index(title) if title in wb.sheetnames else None
        if at is not None:
            wb.remove(wb[title])
        ws = wb.create_sheet(title, at)
        for r in [header, *rows]:
            ws.append([x.item() if hasattr(x, "item") else x for x in r])
        for i, row in enumerate(ws.iter_rows()):
            for c in row:
                c.font = Font(name=FONT, size=SIZE, bold=i == 0)
        for i, col in enumerate(ws.iter_cols(), 1):
            ws.column_dimensions[get_column_letter(i)].width = min(
                90, 2 + max(len(str(c.value)) for c in col if c.value is not None))
        ws.freeze_panes = "A2"
    try:
        wb.save(path)
    except PermissionError:
        raise SystemExit(f"Close the workbook and rerun: {path}")


def area_sheet(geom, R):
    head = ["2D area", "Cells", "Cells without table", "Faces", "Faces without table",
            "Min cell elev", "Max cell elev in tables", "Tables last computed", "Mesh saved", "Terrain", "Land cover"]
    rows = []
    for a in geom.areas:
        z = a.data["Cells Minimum Elevation"]
        v = a.data["Cells Volume Elevation Values"]
        rows.append([a.name, a.n_cells, int((~a.cell_ok).sum()), a.n_faces, int((~a.face_ok).sum()),
                     None if z is None else float(rnd(np.nanmin(z[:a.n_cells]), R["elevation"])),
                     None if v is None or not len(v) else float(rnd(np.nanmax(v[:, 0]), R["elevation"])),
                     a.attrs.get("Property Tables Last Computed"), a.attrs.get("Data Date"),
                     a.attrs.get("Terrain Filename"), a.attrs.get("Land Cover Filename")])
    return head, rows


def area_stats(area, R):
    """{label: text} for one 2D area; '-' where the file has no value."""
    def span(v, step):
        if v is None or not len(v) or np.isnan(v).all():
            return "-"
        low, mid, high = (float(rnd(f(v), R[step])) for f in (np.nanmin, np.nanmean, np.nanmax))
        return f"{low:,.10g} / {mid:,.10g} / {high:,.10g}"

    def per_item(key, n):
        info = area.data[key + " Info"]
        return "-" if info is None else f"{info[:n, 1].mean():.1f}"

    n, m = area.n_cells, area.n_faces
    size, low = area.data["Cells Surface Area"], area.data["Cells Minimum Elevation"]
    same = geom_io.mesh_current(area)
    return {"Cells": f"{n:,}", "Cells without table": f"{int((~area.cell_ok).sum()):,}",
            "Faces": f"{m:,}", "Faces without table": f"{int((~area.face_ok).sum()):,}",
            "Cell area, min / mean / max": span(None if size is None else size[:n], "area"),
            "Cell low point, min / mean / max": span(None if low is None else low[:n], "elevation"),
            "Points per cell table": per_item("Cells Volume Elevation", n),
            "Points per face table": per_item("Faces Area Elevation", m),
            "Mesh built": area.attrs.get("Data Date") or "-",
            "Mesh matches its points": "-" if same is None else "yes" if same else "NO",
            "Tables computed": area.attrs.get("Property Tables Last Computed") or "-",
            "Terrain": area.attrs.get("Terrain Filename") or "-",
            "Land cover": area.attrs.get("Land Cover Filename") or "-"}


def structure_sheet(geom):
    head = ["Structure", "Type", "Table", "Curves", "Points", "Structure edited", "Table made from edit"]
    return head, [[s.name, s.mode, "yes" if s.table is not None else "none",
                   (s.table or {}).get("Number Curves"), (s.table or {}).get("Total number points"),
                   s.edited, (s.table or {}).get("Edited Date/Time")] for s in geom.structures]


def missing_sheet(geom):
    rows = [[a.name, what, int(i)] for a in geom.areas
            for what, ok in (("cell", a.cell_ok), ("face", a.face_ok)) for i in np.flatnonzero(~ok)]
    return ["2D area", "Item", "Index"], rows


def change_sheets(geom, base, found, structs, R):
    """Counts per 2D area, and one row per changed item with old and new table values."""
    counts, items = [], []
    for a in geom.areas:
        c = found[a.name]
        old = next((b for b in base.areas if b.name == a.name), None)
        for what, labels, was, key, low in (
                ("cell", c.cells, c.cell_was, "Cells Volume Elevation", "Cells Minimum Elevation"),
                ("face", c.faces, c.face_was, "Faces Area Elevation", "Faces Minimum Elevation")):
            names, n = np.unique(labels.astype(str), return_counts=True)
            counts += [[a.name, what, x, int(k)] for x, k in zip(names, n)]
            for i in np.flatnonzero(labels != "unchanged"):
                items.append([a.name, what, int(i), labels[i],
                              int(was[i]) if was[i] >= 0 else None,
                              *_ends(old, key, low, was[i], R), *_ends(a, key, low, i, R)])
        counts += [[a.name, "area", r, None] for r in c.reasons]
    counts += [[s, "structure", why, 1] for s, why in structs]
    return {"Changes": (["Item", "Type", "Change", "Count"], counts),
            "Changed items": (["2D area", "Type", "Index", "Change", "Old index",
                               "Old min elev", "Old top elev", "Old top volume / area",
                               "New min elev", "New top elev", "New top volume / area"], items)}


def _ends(area, key, low, i, R):
    """Minimum elevation, and the last row of the table (elevation, volume or flow area)."""
    if area is None or i < 0:
        return [None] * 3
    z = area.data[low]
    ok = area.cell_ok if key.startswith("Cells") else area.face_ok
    top = geom_io.rows(area, key, i)[-1] if ok[i] else None
    return [None if z is None or i >= len(z) else float(rnd(z[i], R["elevation"])),
            None if top is None else float(rnd(top[0], R["elevation"])),
            None if top is None else float(rnd(top[1], R["area"]))]


def computed_sheets(geom, found, done, R, over):
    """Every computed item against the table saved in the geometry file, and the ones that
    differ by more than over. Differences are in percent; see tables_2d.difference."""
    head = ["2D area", "Type", "Index", "Change", "Min elev PTABR", "Min elev RAS",
            "Volume / area diff %", "Wetted perimeter diff %", "Points PTABR", "Points RAS"]
    rows, large = [], []
    for a in geom.areas:
        c = done[a.name]
        for what, tables, ok, key, labels in (
                ("cell", c.cells, a.cell_ok, tables_2d.CELL, found[a.name].cells),
                ("face", c.faces, a.face_ok, tables_2d.FACE, found[a.name].faces)):
            for i, mine in tables.items():
                ras = geom_io.rows(a, key, i) if ok[i] else None
                diff = [None if ras is None else tables_2d.difference(mine, ras, k)
                        for k in ((1,) if what == "cell" else (1, 2))]
                diff += [None] * (2 - len(diff))
                row = [a.name, what, i, labels[i], float(rnd(mine[0, 0], R["elevation"])),
                       None if ras is None else float(rnd(ras[0, 0], R["elevation"])),
                       *[None if d is None else round(d * 100, 2) for d in diff],
                       len(mine), None if ras is None else len(ras)]
                rows.append(row)
                if any(d is not None and d > over for d in diff):
                    large.append(row)
        rows += [[a.name, what, i, "no terrain"] for what, i in c.no_terrain]
    return {"Computed": (head, rows), "Large differences": (head, large)}


# ---- map layers -------------------------------------------------------------------------
def write_layers(path, geom, R, found=None):
    """<geom>_ptab_cells, _faces and _structures, e.g. g01_ptab_cells, so each geometry keeps
    its own layers. Other layers in the file are kept.
    found (from changes.compare) adds a change field."""
    if not geom.crs:
        print("  No coordinate system found for this model; layers are written without one")
    found = found or {}
    path.parent.mkdir(parents=True, exist_ok=True)
    cells, faces = [], []
    for a in geom.areas:
        polys, lines = _mesh_shapes(a, R["coordinate"])
        cells.append(gpd.GeoDataFrame({
            "area2d": a.name, "cell": np.arange(a.n_cells),
            "table": np.where(a.cell_ok, "ok", "none"),
            "min_elev": _column(a, "Cells Minimum Elevation", a.n_cells, R["elevation"]),
            "surf_area": _column(a, "Cells Surface Area", a.n_cells, R["area"]),
            "mann_n": _column(a, "Cells Center Manning's n", a.n_cells, R["n"]),
            **({"change": found[a.name].cells} if a.name in found else {}),
        }, geometry=polys, crs=geom.crs or None))
        faces.append(gpd.GeoDataFrame({
            "area2d": a.name, "face": np.arange(a.n_faces),
            "table": np.where(a.face_ok, "ok", "none"),
            "min_elev": _column(a, "Faces Minimum Elevation", a.n_faces, R["elevation"]),
            **({"change": found[a.name].faces} if a.name in found else {}),
        }, geometry=lines, crs=geom.crs or None))
    st = [s for s in geom.structures if len(s.line) > 1]
    pre = geom.path.name.split(".")[-2] + "_ptab_"      # model.g01.hdf -> g01_ptab_
    layers = {pre + "cells": cells, pre + "faces": faces}
    if st:
        layers[pre + "structures"] = [gpd.GeoDataFrame({
            "name": [s.name for s in st], "type": [s.mode for s in st],
            "table": ["ok" if s.table is not None else "none" for s in st],
        }, geometry=[shapely.LineString(rnd(s.line, R["coordinate"])) for s in st], crs=geom.crs or None)]
    for name, parts in layers.items():
        for i, gdf in enumerate(parts):
            gdf.to_file(path, layer=name, driver="GPKG", engine="pyogrio", mode="a" if i else "w")
    return list(layers)


def _column(a, key, n, step):
    """First n values, blank where the file holds fewer."""
    out = np.full(n, np.nan)
    v = a.data[key]
    if v is not None:
        v = v[:n]
        out[:len(v)] = rnd(v, step)
    return out


def _mesh_shapes(a, step):
    m = Shapes(a)
    rings = (m.ring(i) for i in range(a.n_cells))
    return ([shapely.Polygon(rnd(r, step)) if len(r) > 2 else None for r in rings],
            [shapely.LineString(rnd(m.line(i), step)) for i in range(a.n_faces)])
