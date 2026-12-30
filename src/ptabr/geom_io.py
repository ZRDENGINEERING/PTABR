"""All geometry file (HDF) access. Only write_tables, write_structures and clear_tables change a file.

Layout learned from the model files themselves:
  Geometry/2D Flow Areas/<area>/Cells Volume Elevation Info    start, count per cell
  Geometry/2D Flow Areas/<area>/Cells Volume Elevation Values  elevation, volume
  Geometry/2D Flow Areas/<area>/Faces Area Elevation Info      start, count per face
  Geometry/2D Flow Areas/<area>/Faces Area Elevation Values    elevation, area, wetted perimeter, n
  Geometry/Structures/Property Tables/<structure>              Info, Values
Cell arrays hold the real cells first, then boundary cells, which have no tables.
"""

import xml.etree.ElementTree as ET
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import shapely

AREAS = "Geometry/2D Flow Areas"
STRUCTS = "Geometry/Structures"
TABLES = ("Cells Volume Elevation Info", "Cells Volume Elevation Values",
          "Faces Area Elevation Info", "Faces Area Elevation Values")
MESH = ("Cells Center Coordinate", "Cells FacePoint Indexes", "FacePoints Coordinate", "Faces FacePoint Indexes",
        "Faces Perimeter Info", "Faces Perimeter Values",
        "Cells Face and Orientation Info", "Cells Face and Orientation Values", "Faces Cell Indexes")
PER_ITEM = ("Cells Minimum Elevation", "Cells Surface Area", "Cells Center Manning's n",
            "Faces Minimum Elevation")

IMPERVIOUS = "Percent Impervious"       # group with these, one value per cell, cell and face
IMPERVIOUS_SETS = tuple(f"{IMPERVIOUS}/{k}" for k in ("Percent Impervious", "Cell Center Classifications",
                                                      "Face Center Classifications"))
RELATED = ("FacePoints Elevation", "Faces Low Elevation Centroid", "Faces Profile Info", "Faces Profile Values")
# 2D area fields that describe the mesh; every other field describes the tables
MESH_FIELDS = ("Cell Average Size", "Cell Maximum Index", "Cell Maximum Size", "Cell Minimum Size", "Data Date",
               "Extents", "Min Face Length Ratio", "Version")
COMPUTED = "Property Tables Last Computed"


class LetRas(SystemExit):
    """PTABR cannot make these tables, but HEC-RAS can. The run command then leaves them to it."""


@dataclass
class Area:
    name: str
    n_cells: int            # real cells, without boundary cells
    n_faces: int
    attrs: dict             # saved with the tables
    settings: dict          # current settings of the 2D area
    data: dict              # arrays named in TABLES, MESH and PER_ITEM (None if absent)
    cell_ok: np.ndarray     # True where the cell has a complete table
    face_ok: np.ndarray
    points_time: str = None     # when the computation points last changed


@dataclass
class Structure:
    name: str
    mode: str
    edited: str             # last edit of the structure
    line: np.ndarray
    table: dict = None      # attributes saved with its table; None if it has no table
    inputs: dict = field(default_factory=dict)      # everything its table is made from


@dataclass
class Geometry:
    path: Path
    crs: str                # WKT; see find_crs
    attrs: dict
    areas: list = field(default_factory=list)
    structures: list = field(default_factory=list)
    read_s: float = 0.0     # seconds it took to read


@dataclass
class PlanRun:
    path: Path
    started: datetime
    messages: str           # compute messages saved by the run
    geom_time: str
    data_dates: dict        # area name -> mesh date used by the run


def text(v):
    return v.decode("utf-8", "replace").strip() if isinstance(v, bytes) else str(v).strip()


def _plain(v):
    """HDF attribute or field -> str, number or list."""
    if isinstance(v, bytes):
        return text(v)
    return v.tolist() if hasattr(v, "tolist") else v


def _attrs(o):
    return {k: _plain(v) for k, v in o.attrs.items()}


def _record(row):
    return {k: _plain(row[k]) for k in row.dtype.names}


def parse_date(s):
    """'24DEC2026 17:07:57' -> datetime, else None."""
    try:
        return datetime.strptime(str(s), "%d%b%Y %H:%M:%S")
    except ValueError:
        return None


def open_hdf(path):
    try:
        return h5py.File(path, "r")
    except OSError as e:
        raise SystemExit(f"Cannot open {path} (missing, or in use by a running model?)\n  {e}")


# ---- which geometry ---------------------------------------------------------------------
def _setting(path, key):
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith(key + "="):
                return line.split("=", 1)[1].strip()
    return None


def geometry_path(prj, geom=None):
    """geom such as 'g01', else the current plan's geometry."""
    if not geom:
        plan = _setting(prj, "Current Plan")
        geom = plan and _setting(prj.with_suffix(f".{plan}"), "Geom File")
        if not geom:
            raise SystemExit(f"No current plan geometry in {prj}; set GEOM")
    path = prj.with_suffix(f".{geom}.hdf")
    if not path.is_file():
        raise SystemExit(f"Geometry file not found: {path}")
    return path


# ---- geometry ---------------------------------------------------------------------------
def rows(area, key, i):
    """Table rows of cell or face i; key is 'Cells Volume Elevation' or 'Faces Area Elevation'."""
    start, count = area.data[key + " Info"][i]
    return area.data[key + " Values"][start:start + count]


def has_table(info, values, n):
    """True for each of the first n items whose table exists and is not cut off."""
    ok = np.zeros(n, bool)
    if info is not None and values is not None:
        i = info[:n]
        ok[:len(i)] = (i[:, 1] > 0) & (i[:, 0] + i[:, 1] <= len(values))
    return ok


def read_geometry(path):
    with open_hdf(path) as f:
        g = Geometry(Path(path), text(f.attrs.get("Projection", b"")), _attrs(f["Geometry"]))
        if AREAS in f and "Attributes" in f[AREAS]:
            for row in f[AREAS]["Attributes"][()]:
                g.areas.append(_read_area(f[AREAS], _record(row)))
            times = points_times(g.path)
            for a in g.areas:
                a.points_time = times.get(a.name)
        if STRUCTS in f and "Attributes" in f[STRUCTS]:
            g.structures = _read_structures(f[STRUCTS])
    g.crs = g.crs or find_crs(g)
    return g


def _rasmaps(geom):
    """The .rasmap files beside the geometry, the model's own first."""
    stem = geom.path.name.split(".g")[0].lower()
    return sorted(geom.path.parent.glob("*.rasmap"), key=lambda p: (p.stem.lower() != stem, p.name))


def find_crs(geom):
    """Coordinate system for a geometry file that has none saved: the projection file named
    in a .rasmap, else the terrain's .vrt. '' if neither is there."""
    for rm in _rasmaps(geom):
        node = ET.parse(rm).getroot().find("RASProjectionFilename")
        prj = rm.parent / node.get("Filename") if node is not None and node.get("Filename") else None
        if prj and prj.is_file():
            return prj.read_text(encoding="utf-8-sig", errors="replace").strip()
    hdf = terrain_file(geom)
    vrt = hdf and hdf.with_suffix(".vrt")
    if vrt and vrt.is_file():
        return (ET.parse(vrt).getroot().findtext("SRS") or "").strip()
    return ""


def terrain_file(geom):
    """The geometry's terrain .hdf: its layer name looked up in a .rasmap, because the path
    saved in the geometry can be out of date; else that saved path. None if no terrain."""
    name = geom.attrs.get("Terrain Layername")
    for rm in _rasmaps(geom) if name else ():
        for layer in ET.parse(rm).getroot().iter("Layer"):
            if layer.get("Type") == "TerrainLayer" and layer.get("Name") == name and layer.get("Filename"):
                path = (rm.parent / layer.get("Filename")).resolve()
                if path.is_file():
                    return path
    saved = geom.attrs.get("Terrain Filename")
    return (geom.path.parent / saved).resolve() if saved else None


def terrain_rasters(geom):
    """The terrain's raster files, highest priority first, as listed in its .hdf."""
    hdf = terrain_file(geom)
    if not hdf or not hdf.is_file():
        raise SystemExit(f"Terrain not found: {hdf or 'no terrain named in the geometry'}")
    found = []
    with open_hdf(hdf) as f:
        for g in f["Terrain"].values():
            if isinstance(g, h5py.Group) and "File" in g.attrs:
                found.append((int(g.attrs.get("Priority", 0)), hdf.parent / text(g.attrs["File"])))
    paths = [p for _, p in sorted(found, key=lambda x: x[0])]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing or not paths:
        raise SystemExit(f"Terrain rasters not found: {', '.join(missing) or 'none listed in ' + hdf.name}")
    return paths


def terrain_changes(geom):
    """([(modification name, shape, reach, channel)], points along raster seams) saved in the
    terrain .hdf on top of its rasters. channel is (half width, side slope, stations,
    elevations) for a channel that only lowers the ground, else None."""
    mods, seams = [], np.empty((0, 2))
    with open_hdf(terrain_file(geom)) as f:
        for name, g in f.get("Modifications", {}).items():
            kind = next((k for k in ("Polyline", "Polygon") if k + " Points" in g), None)
            if "Rectangles" in g:
                # columns X, Y, Width, Height, AngleRotation; the file does not say if X, Y is the
                # center or a corner, so the reach is the whole diagonal, right for both
                for k, (x, y, wide, high) in enumerate(g["Rectangles"][()][:, :4].tolist()):
                    r = _record(g["Attributes"][k]) if "Attributes" in g else {}
                    mods.append((r.get("Name") or name, shapely.Point(x, y), float(np.hypot(wide, high)), None))
                continue
            if kind is None or "Attributes" not in g:
                raise LetRas(f"Terrain modification {name}: this type is not supported yet")
            pts = g[kind + " Points"][()]
            for k, (row, (start, count)) in enumerate(zip(g["Attributes"][()], g[kind + " Info"][()][:, :2])):
                p = pts[start:start + count, :2]
                shape = shapely.LineString(p) if kind == "Polyline" else shapely.Polygon(p)
                reach = sum(float(row[n]) for n in ("Top Width", "Max Reach") if n in row.dtype.names)
                r, channel = _record(row), None
                if (kind == "Polyline" and text(g.attrs.get("Subtype", b"")) == "Channel" and "Profile Info" in g
                        and r["Elevation Type"] == "SetIfLower" and r["Left Slope"] == r["Right Slope"]):
                    i, c = g["Profile Info"][k]
                    sta, z = g["Profile Values"][i:i + c].T.astype(float)
                    channel = r["Top Width"] / 2, r["Left Slope"], sta, z
                    reach = r["Top Width"] / 2 + r["Max Reach"]
                mods.append((f"{name}, {r['Name']}" if "Name" in r else name, shape, reach, channel))
        if "Stitch TIN Points" in f["Terrain"]:
            seams = f["Terrain/Stitch TIN Points"][()][:, :2]
    return mods, seams


def land_overrides(path):
    """{name: values as text} for every array a geometry or results file holds on Manning's n,
    infiltration or percent impervious, without the lists of mesh items that the model
    software rebuilds and without the area name, a label it adds when it computes tables."""
    def plain(v):
        return repr({n: v[n].tolist() for n in v.dtype.names if n != "2D Area Name"} if v.dtype.names else v.tolist())
    out = {}
    with open_hdf(path) as f:
        for group in f["Geometry"]:
            if any(w in group for w in ("Land Cover", "Infiltration", "Impervious")):
                f["Geometry"][group].visititems(
                    lambda n, x, g=group: out.update({f"{g}/{n}": x[()]}) if isinstance(x, h5py.Dataset) else None)
    return {k: plain(v) for k, v in out.items()
            if k.split("/")[-1] not in ("External Faces", "Internal Cells", "Internal Faces")}


def fingerprint(path, name, key):
    """A fingerprint HEC-RAS saved with an area's tables, as bytes; None if there is none."""
    with open_hdf(path) as f:
        a = f[AREAS].get(name)
        return np.asarray(a.attrs[key]).tobytes() if a is not None and key in a.attrs else None


def read_land_cover(geom, name, column_name="ManningsN"):
    """(raster, {value: land cover}, {land cover: layer n}, {land cover: geometry n},
    [(region polygon, {land cover: n})], [(polygon, land cover)] drawn over the raster).
    name is the path saved in the geometry. Another column than n comes without the geometry's values."""
    path = (geom.path.parent / name).resolve()
    with open_hdf(path) as f:
        names = {int(r["ID"]): text(r["Name"]) for r in f["Raster Map"][()]}
        layer = {text(r["Name"]): float(r[column_name]) for r in f["Variables"][()]}
        drawn = f.get("Classification Polygons")
        drawn = [] if drawn is None else list(zip(_polygons(drawn, "Land cover polygons"),
                                                  (text(r["Classification"]) for r in drawn["Attributes"][()])))
    base, regions = {}, []
    with open_hdf(geom.path) as f:
        g = f.get("Geometry/Land Cover (Manning's n)")
        if column_name == "ManningsN" and g is not None and "Calibration Table" in g:
            t = g["Calibration Table"][()]
            column = lambda k: {text(r[0]): float(r[k]) for r in t if np.isfinite(r[k])}
            base = column(1)
            regions = [(p, column(2 + k)) for k, p in enumerate(_polygons(g, "Manning's n calibration regions"))]
    return path.with_suffix(".tif"), names, layer, base, regions, drawn


def _polygons(g, what):
    out = []
    for start, count, _, parts in g["Polygon Info"][()] if "Polygon Info" in g else ():
        if parts != 1:
            raise LetRas(f"{what} with several parts are not supported yet")
        out.append(shapely.Polygon(g["Polygon Points"][start:start + count]))
    return out


# ---- is the mesh built from the current points? -------------------------------------------
def points_times(path):
    """2D area name -> time its computation points were last changed, from the geometry text
    file beside the .hdf. Empty if that file is missing."""
    out, name = {}, None
    txt = path.with_suffix("")
    if txt.is_file():
        with open(txt, encoding="latin-1") as f:
            for line in f:
                if line.startswith("Storage Area="):
                    name = line.split("=", 1)[1].split(",")[0].strip()
                elif line.startswith("Storage Area 2D PointsPerimeterTime="):
                    out[name] = line.split("=", 1)[1].strip()
    return out


def mesh_current(area):
    """True if the saved cells were built from the current points. Both must carry the same
    time: with a later mesh time HEC-RAS rebuilds the mesh and drops the tables (tested).
    None if the times are not there to compare."""
    if len(area.data["Cells FacePoint Indexes"]) < area.n_cells:
        return False
    points, mesh = parse_date(area.points_time), parse_date(area.attrs.get("Data Date"))
    return None if points is None or mesh is None else points == mesh


def require_current_mesh(geom):
    for a in geom.areas:
        if mesh_current(a) is False:
            raise LetRas(f"{geom.path.name}, {a.name}: the mesh and its points have different times "
                             f"(points {a.points_time}, mesh {a.attrs.get('Data Date')}). "
                             f"The run command updates it.")


def stray_reference_lines(geom):
    """Reference lines that touch no 2D area and no cross section. HEC-RAS 7.0.2 crashes on
    them when the simulation starts (tested); reference points and areas do no harm."""
    with open_hdf(geom.path) as f:
        g = f["Geometry"]
        lines = g.get("Reference Lines")
        if lines is None or "Attributes" not in lines or "2D Flow Areas/Polygon Info" not in g:
            return []
        areas = _shapes(g["2D Flow Areas"], "Polygon", shapely.Polygon)
        paths = _shapes(lines, "Polyline", shapely.LineString)
        rows = lines["Attributes"][()]
        on_1d = rows["USXSID"] >= 0 if "USXSID" in rows.dtype.names else np.zeros(len(rows), bool)
        return [text(r["Name"]) for r, p, x in zip(rows, paths, on_1d)
                if not x and not shapely.intersects(areas, p).any()]


def _shapes(grp, kind, make):
    pts = grp[f"{kind} Points"][()]
    return [make(pts[i:i + n]) for i, n in grp[f"{kind} Info"][()][:, :2].tolist()]


def _read_area(grp, settings):
    name = settings["Name"]
    if name not in grp:
        raise SystemExit(f"2D area {name} has no mesh in the geometry file")
    a = grp[name]
    d = {k: a[k][()] if k in a else None for k in TABLES + MESH + PER_ITEM}
    if d["Cells FacePoint Indexes"] is None or d["Faces FacePoint Indexes"] is None:
        raise SystemExit(f"2D area {name} has no mesh in the geometry file")
    n_cells, n_faces = int(settings["Cell Count"]), len(d["Faces FacePoint Indexes"])
    return Area(name, n_cells, n_faces, _attrs(a), settings, d,
                has_table(d[TABLES[0]], d[TABLES[1]], n_cells),
                has_table(d[TABLES[2]], d[TABLES[3]], n_faces))


def _read_structures(grp):
    out = []
    info, pts = grp["Centerline Info"][()], grp["Centerline Points"][()]
    tables = grp.get("Property Tables", {})
    parts = _structure_inputs(grp)
    for k, (row, (start, count)) in enumerate(zip(grp["Attributes"][()], info[:, :2])):
        r = _record(row)
        key = r["Groupname"]
        name = r["Connection"] or " ".join(x for x in (r["River"], r["Reach"], r["RS"]) if x)
        out.append(Structure(name, r["Mode"] or r["Type"], r["Last Edited"],
                             pts[start:start + count],
                             _attrs(tables[key]) if key and key in tables else None, parts(k, row)))
    return out


def _structure_inputs(grp):
    """Function giving the saved inputs of structure k: its fields, bridge coefficients, piers,
    ground and deck profiles, and Manning's n. Row numbers into shared lists are left out."""
    get = lambda name: grp[name][()] if name in grp else None
    table, coef, piers = get("Table Info"), get("Bridge Coefficient Attributes"), get("Pier Attributes")
    lists = {"Profile": get("Profile Data"), "Mann": get("Mannings Data"), "Pier": get("Pier Data")}

    def cut(row, kind):
        for n in row.dtype.names:
            if n.endswith("(Index)") and kind in n and lists["Pier" if kind == "" else kind] is not None:
                i, c = int(row[n]), int(row[n.replace("(Index)", "(Count)")])
                yield n, lists["Pier" if kind == "" else kind][i:i + c] if c else np.empty((0, 2))

    def one(k, row):
        out = {n: row[n] for n in row.dtype.names if n not in ("SNN ID", "Last Edited")}
        if table is not None:
            out.update(cut(table[k], "Profile"))
            out.update(cut(table[k], "Mann"))
        for what, rows in (("coefficients", coef), ("pier", piers)):
            if rows is None:
                continue
            for j, r in enumerate(rows[rows["Structure ID"] == k]):
                out.update({f"{what} {j} {n}": r[n] for n in r.dtype.names
                            if n != "Structure ID" and not n.endswith("(Index)")})
                if what == "pier":
                    out.update({f"pier {j} {n}": v for n, v in cut(r, "")})
        return out
    return one


# ---- plan results -----------------------------------------------------------------------
def latest_run(geom):
    """Newest plan result that used this geometry, or None. Also returns the names of
    plan files that could not be opened."""
    runs, skipped = [], []
    stem = geom.path.name.split(".g")[0]
    for p in sorted(geom.path.parent.glob(f"{stem}.p[0-9][0-9].hdf")):
        try:
            f = h5py.File(p, "r")
        except OSError:
            skipped.append(p.name)
            continue
        with f:
            run = _plan_run(f, p, geom)
            if run:
                runs.append(run)
    return max(runs, key=lambda r: r.started, default=None), skipped


def plan_run(geom, plan):
    """Results of one plan made with this geometry, or None."""
    p = geom.path.with_name(f"{geom.path.name.split('.g')[0]}.{plan}.hdf")
    if not p.is_file():
        return None
    with open_hdf(p) as f:
        return _plan_run(f, p, geom)


def messages(path):
    """Compute messages of a results file, also of a run that stopped early."""
    if not path.is_file():
        return ""
    with open_hdf(path) as f:
        msg = f.get("Results/Summary/Compute Messages (text)")
        return text(np.ravel(msg[()])[0]) if msg is not None else ""


def _plan_run(f, p, geom):
    info, msg = f.get("Plan Data/Plan Information"), f.get("Results/Summary/Compute Messages (text)")
    if info is None or msg is None or AREAS not in f:
        return None
    if text(info.attrs.get("Geometry Filename", b"")) != geom.path.name[:-4]:
        return None
    m = text(np.ravel(msg[()])[0])
    return PlanRun(p, _started(m), m, _attrs(f["Geometry"]).get("Geometry Time"),
                   {k: _attrs(v).get("Data Date") for k, v in f[AREAS].items() if isinstance(v, h5py.Group)})


def _started(messages):
    for line in messages.splitlines():
        if line.startswith("Simulation started at:"):
            try:
                return datetime.strptime(line.split(":", 1)[1].strip(), "%d%b%Y %I:%M:%S %p")
            except ValueError:
                break
    return datetime.min


def same_tables(area, plan_path):
    """True if the plan result holds exactly the same cell and face tables."""
    with open_hdf(plan_path) as f:
        a = f[AREAS].get(area.name)
        for k in TABLES:
            mine = area.data[k]
            if a is None or mine is None or k not in a or a[k].shape != mine.shape:
                return False
            if not np.array_equal(a[k][()], mine, equal_nan=True):
                return False
    return True


# ---- save -------------------------------------------------------------------------------
def read_related(path, name):
    with open_hdf(path) as f:
        a = f[AREAS][name]
        gone = [k for k in RELATED if k not in a]
        if gone or COMPUTED not in a.attrs:
            raise LetRas(f"{path.name}, {name}: tables are incomplete ({', '.join(gone) or COMPUTED})")
        if any("Infiltration" in k for k in a):
            raise LetRas(f"{name}: PTABR does not compute infiltration values for cells yet")
        if IMPERVIOUS in a and any("Impervious" in k for k in f["Geometry"]):
            raise LetRas(f"{name}: percent impervious values set in the geometry are not supported yet")
        return {k: a[k][()] for k in RELATED + (IMPERVIOUS_SETS if IMPERVIOUS in a else ())}


def _raw_attrs(o):
    """Attributes with their exact stored type. The model software saves hashes as bit fields;
    written back as plain integers it takes them for changed inputs."""
    out = {}
    for name in o.attrs:
        a = h5py.h5a.open(o.id, name.encode())
        value = np.empty(a.shape, a.dtype)
        a.read(value, mtype=a.get_type())
        out[name] = (a.get_type(), a.get_space(), value)
    return out


def _write_raw(o, name, raw):
    kind, space, value = raw
    if name in o.attrs:
        del o.attrs[name]
    h5py.h5a.create(o.id, name.encode(), kind, space).write(value, mtype=kind)


def write_structures(path, base_path, names):
    """Replace the structure tables with the base file's tables for the structures in names.
    The numbers that link tables to structures are set for this geometry."""
    try:
        f = h5py.File(path, "r+")
    except OSError as e:
        raise SystemExit(f"Cannot write to {path}; nothing saved. Close the model and rerun.\n  {e}")
    with f, open_hdf(base_path) as b:
        new, old = f[STRUCTS], b[STRUCTS]
        if "Property Tables" in new:
            del new["Property Tables"]
        was = {text(r["Connection"]): text(r["Groupname"]) for r in old["Attributes"][()]}
        group = new.create_group("Property Tables")
        for k, raw in _raw_attrs(old["Property Tables"]).items():
            _write_raw(group, k, raw)
        n = 0
        for r in new["Attributes"][()]:
            if text(r["Connection"]) not in names:
                continue
            n += 1
            key = text(r["Groupname"])
            b.copy(old["Property Tables"][was[text(r["Connection"])]], group, key)
            for k, v in (("IB Curve Number", n), ("SSN ID", r["SNN ID"])):
                if k in group[key].attrs:
                    group[key].attrs.modify(k, v)
        if "NRCF" in group.attrs:
            group.attrs.modify("NRCF", n)
        for k, raw in _raw_attrs(old).items():
            if k not in new.attrs:
                _write_raw(new, k, raw)


def clear_tables(path, name):
    """Remove the tables of one 2D area so HEC-RAS builds them all. For tables that were cut
    short: it can take those as current and then stop with an error."""
    with h5py.File(path, "r+") as f:
        a = f[AREAS][name]
        for k in list(a.attrs):
            if k not in MESH_FIELDS:
                del a.attrs[k]
        for k in {*TABLES, *PER_ITEM, *RELATED, IMPERVIOUS} & set(a):
            del a[k]


def _write_chunks(d, v):
    """Compress on all cores and write; HDF5 itself compresses on one. Returns
    [(position, stored bytes)], to check the file against."""
    n = d.chunks[0]

    def pack(i):
        part = v[i:i + n]
        if len(part) < n:
            part = np.concatenate([part, np.full((n - len(part),) + v.shape[1:], d.fillvalue, v.dtype)])
        return (i,) + (0,) * (v.ndim - 1), zlib.compress(np.ascontiguousarray(part), 1)

    with ThreadPoolExecutor() as pool:
        out = list(pool.map(pack, range(0, len(v), n)))
    for at, raw in out:
        d.id.write_direct_chunk(at, raw)
    return out


def write_tables(path, name, base_path, arrays, leave_out=()):
    """Replace the property tables of one 2D area. Layout, dataset attributes and table
    status fields are taken from the base file, whose tables have the same inputs. Fields
    named in leave_out are not written.

    The status fields are removed first and written back last, after the file has been read
    back and checked, so a failed save is never marked current."""
    with open_hdf(base_path) as b:
        old = b[AREAS][name]
        status = {k: v for k, v in _raw_attrs(old).items() if k not in MESH_FIELDS and k not in leave_out}
        groups = {g: _raw_attrs(old[g]) for g in {k.split("/")[0] for k in arrays if "/" in k}}
        layout = {k: (old[k].dtype, old[k].chunks, old[k].fillvalue, _raw_attrs(old[k])) for k in arrays}
    kind, space, was = status[COMPUTED]
    status[COMPUTED] = kind, space, np.array(datetime.now().strftime("%d%b%Y %H:%M:%S").upper().encode(), was.dtype)
    try:
        f = h5py.File(path, "r+")
    except OSError as e:
        raise SystemExit(f"Cannot write to {path}; nothing saved. Close the model and rerun.\n  {e}")
    with f:
        a = f[AREAS][name]
        for k in list(a.attrs):
            if k not in MESH_FIELDS:
                del a.attrs[k]
        f.flush()
        stored = {}
        for g, attrs in groups.items():
            if g in a:
                del a[g]
            a.create_group(g)
            for x, raw in attrs.items():
                _write_raw(a[g], x, raw)
        for k, v in arrays.items():
            dtype, chunks, fill, attrs = layout[k]
            if k in a:
                del a[k]
            d = a.create_dataset(k, v.shape, dtype, chunks=(chunks[0],) + v.shape[1:], maxshape=(None,) + v.shape[1:],
                                 fillvalue=fill, compression="gzip", compression_opts=1)
            stored[k] = _write_chunks(d, v.astype(dtype, copy=False))
            for x, raw in attrs.items():
                _write_raw(d, x, raw)
    with h5py.File(path, "r+") as f:
        a = f[AREAS][name]
        bad = [k for k, v in arrays.items() if a[k].shape != v.shape or any(
            a[k].id.read_direct_chunk(at)[1] != raw for at, raw in stored[k])]
        n = int(next(r["Cell Count"] for r in f[AREAS]["Attributes"][()] if text(r["Name"]) == name))
        for key, count in (("Cells Volume Elevation", n), ("Faces Area Elevation", len(a["Faces FacePoint Indexes"]))):
            if not has_table(a[key + " Info"][()], a[key + " Values"], count).all():
                bad.append(key)
        if bad:
            raise SystemExit(f"{path.name}, {name}: saved tables did not read back correctly ({', '.join(bad)}); "
                             f"left unmarked, so they will be recomputed")
        for k, raw in status.items():
            _write_raw(a, k, raw)
