"""Are the property tables complete and current? Each check returns rows
(item, check, result, detail); verdict() combines them per 2D area.

  mesh        always run: the mesh was built from the current computation points
  exists      every real cell and face has a complete table
  ras_status  what the model software itself reported in the newest run, and whether the
              geometry and tables are still the ones it looked at
  inputs      what the tables were made from, saved with them, against the files, settings and
              regions now. These are the fields HEC-RAS 7.0.2 reacted to when each was changed
              alone on a small model; a missing one counts as a change there too
"""

from datetime import datetime
from pathlib import Path

from . import geom_io

OK, FAIL, NOTE = "ok", "FAIL", "note"

# saved with the tables -> current 2D area setting
SETTINGS = {
    "Cell Volume Tolerance": "Cell Vol Tol",
    "Cell Minimum Area Fraction": "Cell Min Area Fraction",
    "Face Profile Tolerance": "Face Profile Tol",
    "Face Area Elevation Tolerance": "Face Area Tol",
    "Face Area Conveyance Ratio": "Face Conv Ratio",
    "Laminar Depth": "Laminar Depth",
    "Manning's n": "Mann",
    "Composite LC": "Composite LC",
    "Multiple Face Mann n": "Multiple Face Mann n",
}
FILES = {"Terrain": ("Terrain Filename", "Terrain File Date"),
         "Land cover": ("Land Cover Filename", "Land Cover Date Last Modified"),
         "Percent impervious": ("Percent Impervious Filename", "Percent Impervious Date Last Modified")}
# regions and values set in the geometry: their groups, the layer they belong to, and the
# fingerprint saved with the tables
REGIONS = {"Manning's n regions": ("Land Cover", "Land Cover Filename", "Property Tables LC Hash"),
           "Percent impervious regions": ("Impervious", "Percent Impervious Filename",
                                          "Percent Impervious Override Table Hash")}
DATE_TOL_S = 2      # file dates can shift this much when copied


def mesh(geom):
    rows = []
    for a in geom.areas:
        ok = geom_io.mesh_current(a)
        rows.append((a.name, "mesh", NOTE if ok is None else OK if ok else FAIL,
                     f"points changed {a.points_time}, mesh built {a.attrs.get('Data Date')}"))
    return rows


def input_path(geom, what, name):
    """File behind a saved terrain or land cover name."""
    return geom_io.terrain_file(geom) if what == "Terrain" else geom.path.parent / Path(name)


def exists(geom):
    rows = []
    for a in geom.areas:
        for what, ok in (("cells", a.cell_ok), ("faces", a.face_ok)):
            n = int((~ok).sum())
            rows.append((a.name, "exists", FAIL if n else OK, f"{n:,} of {len(ok):,} {what} have no table"))
    for s in geom.structures:
        if s.table is None:
            rows.append((s.name, "exists", NOTE, f"no table saved ({s.mode})"))
    return rows


def ras_status(geom):
    run, skipped = geom_io.latest_run(geom)
    rows = [(p, "ras_status", NOTE, "plan result could not be opened; skipped") for p in skipped]
    for a in geom.areas:
        if run is None:
            rows.append((a.name, "ras_status", NOTE, "no run found for this geometry"))
            continue
        said = [x.strip() for x in run.messages.splitlines()
                if x.strip().startswith(a.name + ":") and "property tables" in x.lower()]
        when = f"{run.path.name}, {run.started:%d %b %Y %H:%M}"
        if not said:
            rows.append((a.name, "ras_status", NOTE, f"no table status reported ({when})"))
            continue
        current = all(x.lower().endswith("tables are current.") for x in said)
        rows.append((a.name, "ras_status", OK if current else NOTE, f"{' | '.join(said)} ({when})"))
        moved = (run.geom_time != geom.attrs.get("Geometry Time")
                 or run.data_dates.get(a.name) != a.attrs.get("Data Date"))
        if moved:
            rows.append((a.name, "ras_status", NOTE, "geometry edited since that run"))
        elif not geom_io.same_tables(a, run.path):
            rows.append((a.name, "ras_status", NOTE, "tables differ from the ones in that run"))
    return rows


def inputs(geom):
    rows = []
    for a in geom.areas:
        if a.data[geom_io.TABLES[0]] is None and a.data[geom_io.TABLES[2]] is None:
            continue
        rows += [(a.name, "inputs", *r) for r in made_from(geom, a, a.attrs) + _regions(geom, a)]
    for s in geom.structures:
        if s.table is not None:
            x = s.table.get("Edited Date/Time")
            rows.append((s.name, "inputs", OK if x == s.edited else FAIL,
                         f"structure edited {s.edited}, table made from {x}"))
    return rows


def made_from(geom, area, saved):
    """[(result, detail)]: the layers and settings saved with a set of tables, against the
    area's now."""
    rows = []
    for what, (name_key, date_key) in FILES.items():
        was, now = saved.get(name_key) or "", geom.attrs.get(name_key) or ""
        if not was and not now:
            continue
        if Path(was) != Path(now):
            rows.append((FAIL, f"{what}: {was or 'none'} in tables, {now or 'none'} now"))
            continue
        rows.append(_file_date(what, input_path(geom, what, now), geom_io.parse_date(saved.get(date_key))))
    for saved_key, now_key in SETTINGS.items():
        x, y = saved.get(saved_key), area.settings.get(now_key)
        if y is None:
            continue
        same = x is not None and abs(float(x) - float(y)) < 1e-6
        rows.append((OK if same else FAIL,
                     f"{saved_key}: {'not saved' if x is None else f'{float(x):g}'} in tables, {float(y):g} now"))
    return rows


def _regions(geom, area):
    """How HEC-RAS makes the fingerprints is not published, so the values are compared with
    those in the newest run, if that run had tables with the same fingerprint."""
    rows, run, now = [], None, None
    for what, (word, layer, key) in REGIONS.items():
        if not geom.attrs.get(layer):
            continue
        run = run or geom_io.latest_run(geom)
        now = geom_io.land_overrides(geom.path) if now is None else now
        mine = {k: v for k, v in now.items() if word in k.split("/")[0]}
        mark = geom_io.fingerprint(geom.path, area.name, key)
        if mark is None:
            rows.append((FAIL if mine else OK, f"{what}: no fingerprint in tables, {'some' if mine else 'none'} now"))
        elif run[0] is None or geom_io.fingerprint(run[0].path, area.name, key) != mark:
            rows.append((NOTE, f"{what}: no run with these tables to compare with"))
        else:
            was = {k: v for k, v in geom_io.land_overrides(run[0].path).items() if word in k.split("/")[0]}
            diff = sorted(k for k in was.keys() | mine.keys() if was.get(k) != mine.get(k))
            rows.append((FAIL if diff else OK, f"{what}: {'changed since' if diff else 'same as in'} "
                                               f"{run[0].path.name}" + (f" ({', '.join(diff)})" if diff else "")))
    return rows


def _file_date(what, path, saved):
    if not path.is_file():
        return FAIL, f"{what} file not found: {path}"
    now = datetime.fromtimestamp(path.stat().st_mtime)
    if saved is None:
        return FAIL, f"{what}: no date in tables, {now:%d %b %Y %H:%M:%S} now"
    same = abs((now - saved).total_seconds()) <= DATE_TOL_S
    return OK if same else FAIL, f"{what} dated {saved:%d %b %Y %H:%M:%S} in tables, {now:%d %b %Y %H:%M:%S} now"


CHECKS = {"exists": exists, "ras_status": ras_status, "inputs": inputs}


def run(geom, names):
    unknown = [n for n in names if n not in CHECKS]
    if unknown:
        raise SystemExit(f"Unknown checks {unknown}; choose from {list(CHECKS)}")
    return mesh(geom) + [r for n in names for r in CHECKS[n](geom)]


def verdict(area, rows, names):
    """One status per 2D area, from the checks that were run."""
    mine = [r for r in rows if r[0] == area.name]
    failed = {r[1] for r in mine if r[2] == FAIL}
    if "mesh" in failed:
        return "MESH OUT OF DATE"
    if "exists" in failed:
        return "INCOMPLETE"
    if "inputs" in failed:
        return "INPUTS CHANGED"
    ras = [r for r in mine if r[1] == "ras_status"]
    if "ras_status" not in names:
        return "RAS STATUS NOT CHECKED"
    if ras and all(r[2] == OK for r in ras):
        return "CURRENT"
    if any(r[2] == OK for r in ras):
        return "CHANGED SINCE LAST RAS CHECK"
    return "NOT CONFIRMED BY RAS"
