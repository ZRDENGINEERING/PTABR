"""Commands: read, summary, check, changes, compute, save, and all (every step but save).
compute and save add a row to timings.csv in the output folder."""
import csv
import sys
from datetime import datetime
from time import perf_counter

import numpy as np

from . import assemble, cfg, changes as chg, checks, geom_io, landcover, mesh, report, tables_2d, terrain


def _book(paths, geom):
    return paths.out_dir / f"{geom.path.name[:-4]}_ptabr.xlsx"


def read(s, paths, geom):
    print(geom.path)
    for a in geom.areas:
        print(f"  {a.name}: {a.n_cells:,} cells, {a.n_faces:,} faces")
    n = sum(x.table is not None for x in geom.structures)
    print(f"  {len(geom.structures)} structures, {n} with tables")


def summary(s, paths, geom):
    geom_io.require_current_mesh(geom)
    book = _book(paths, geom)
    report.write_sheets(book, {"Areas": report.area_sheet(geom, s["ROUND"]),
                               "Structures": report.structure_sheet(geom)})
    layers = report.write_layers(paths.gpkg, geom, s["ROUND"])
    print(f"  {book}\n  {paths.gpkg}: {', '.join(layers)}")


def check(s, paths, geom):
    names = s["CHECKS"]
    rows = checks.run(geom, names)
    status = [(a.name, checks.verdict(a, rows, names)) for a in geom.areas]
    sheets = {"Status": (["2D area", "Status"], status),
              "Checks": (["Item", "Check", "Result", "Detail"], rows)}
    if "exists" in names:
        sheets["Missing"] = report.missing_sheet(geom)
    book = _book(paths, geom)
    report.write_sheets(book, sheets)
    for name, st in status:
        print(f"  {name}: {st}")
    for r in rows:
        if r[2] == checks.FAIL or s.get("DEBUG"):
            print(f"    {r[2]}  {r[0]}: {r[3]}")
    print(f"  {book}")


def _log_time(paths, geom, base, command, done, marks):
    """marks: perf_counter at the start, after compare, after compute and at the end."""
    log = paths.out_dir / "timings.csv"
    log.parent.mkdir(parents=True, exist_ok=True)
    new = not log.is_file()
    compare, work, finish = np.diff(marks)
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "geometry", "base", "command", "cells", "faces", "cells computed", "faces computed",
                        "read and compare s", "compute s", "write s", "total s"])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), geom.path.name, base.path.name, command,
                    sum(a.n_cells for a in geom.areas), sum(a.n_faces for a in geom.areas),
                    sum(len(c.cells) for c in done.values()), sum(len(c.faces) for c in done.values()),
                    *(round(x, 1) for x in (compare, work, finish, marks[-1] - marks[0]))])
    print(f"  Time: read and compare {compare:.1f} s, compute {work:.1f} s, write {finish:.1f} s, "
          f"total {marks[-1] - marks[0]:.1f} s")


def _changed(s, paths, geom):
    """Base geometry, and what changed from it in each 2D area."""
    if not s.get("BASE"):
        raise SystemExit("Set BASE to the geometry to compare with, e.g. \"g01\"")
    base = geom_io.read_geometry(geom_io.geometry_path(paths.prj, s["BASE"]))
    geom_io.require_current_mesh(geom)
    geom_io.require_current_mesh(base)
    return base, {a.name: chg.compare(geom, a, base) for a in geom.areas}


def changes(s, paths, geom):
    base, found = _changed(s, paths, geom)
    structs = chg.structures(geom, base)
    book = _book(paths, geom)
    sheets = report.change_sheets(geom, base, found, structs, s["ROUND"])
    report.write_sheets(book, sheets)
    report.write_layers(paths.gpkg, geom, s["ROUND"], found)
    print(f"  Changes from {s['BASE']}:")
    for item, what, why, n in sheets["Changes"][1]:
        print(f"    {item}: {what} {why}" + (f" {n:,}" if n is not None else ""))
    print(f"  {book}\n  {paths.gpkg}")


def _compute(geom, found):
    ground = terrain.for_geometry(geom)
    for a in geom.areas:
        c = found[a.name]
        touched = terrain.not_applied(geom, mesh.Shapes(a), np.flatnonzero(c.cells != "unchanged").tolist(),
                                      np.flatnonzero(c.faces != "unchanged").tolist())
        if touched:
            raise SystemExit(f"{a.name}: changed cells or faces touch terrain modifications PTABR does not apply "
                             f"({'; '.join(touched)}). Let the model software compute this geometry.")
    done = {a.name: tables_2d.compute(a, found[a.name], ground, landcover.for_area(geom, a)) for a in geom.areas}
    print(f"  {sum(len(c.cells) for c in done.values()):,} cells and "
          f"{sum(len(c.faces) for c in done.values()):,} faces computed")
    return done


def compute(s, paths, geom):
    """Tables for the changed cells and faces, compared with the ones in the geometry file.
    Nothing is saved to the model."""
    marks = [perf_counter() - geom.read_s]
    base, found = _changed(s, paths, geom)
    marks.append(perf_counter())
    done = _compute(geom, found)
    marks.append(perf_counter())
    over = s.get("LIST_OVER", 0.01)
    sheets = report.computed_sheets(geom, found, done, s["ROUND"], over)
    book = _book(paths, geom)
    report.write_sheets(book, sheets)
    rows, large = sheets["Computed"][1], sheets["Large differences"][1]
    for what in ("cell", "face"):
        mine = [r for r in rows if r[1] == what and len(r) > 4]
        for col, name in ((6, "volume" if what == "cell" else "area"), (7, "wetted perimeter")):
            d = [r[col] for r in mine if r[col] is not None]
            if d:
                print(f"  {what}s: {len(mine):,} computed, {name} difference "
                      f"median {np.median(d):.2f}%, 95th percentile {np.percentile(d, 95):.2f}%, max {max(d):.2f}%")
        print(f"  {what}s over {over:.0%}: {sum(r[1] == what for r in large):,}")
    missing = sum(len(c.no_terrain) for c in done.values())
    if missing:
        print(f"  No terrain under {missing:,} cells or faces")
    print(f"  {book}")
    _log_time(paths, geom, base, "compute", done, marks + [perf_counter()])


def save(s, paths, geom):
    """Compute the changed tables, add the unchanged ones from the base, and write them into
    the geometry file, marked current. Stops before writing if an input differs."""
    marks = [perf_counter() - geom.read_s]
    base, found = _changed(s, paths, geom)
    if base.path == geom.path:
        raise SystemExit("BASE and GEOM are the same geometry; nothing saved")
    why = [r for c in found.values() for r in c.reasons]
    olds = {b.name: b for b in base.areas}
    why += [f"{b.name}: base tables are incomplete" for b in base.areas if not (b.cell_ok.all() and b.face_ok.all())]
    if why:
        raise SystemExit("Not saved, because the base tables were made from different inputs:\n  " + "\n  ".join(why))
    marks.append(perf_counter())
    done = _compute(geom, found)
    marks.append(perf_counter())
    ready = {a.name: assemble.arrays(a, olds[a.name], geom_io.read_related(base.path, a.name),
                                     found[a.name], done[a.name]) for a in geom.areas}
    kept = _save_structures(geom, base, s["BASE"])
    for name, arrays in ready.items():
        geom_io.write_tables(geom.path, name, base.path, arrays, () if kept else ("Connection Profile Hash",))
        c = found[name]
        print(f"  {name}: saved {int((c.cells == 'unchanged').sum()):,} cells and "
              f"{int((c.faces == 'unchanged').sum()):,} faces from {s['BASE']}, the rest computed")
    print(f"  {geom.path}")
    _log_time(paths, geom, base, "save", done, marks + [perf_counter()])


def _save_structures(geom, base, base_name):
    """Structure tables do not depend on the mesh, so they are kept. An edited structure's old
    table carries its old edit date, so HEC-RAS sees that and recomputes that one only. None are
    kept if a structure is new, removed or changed without a new edit date.
    True if no structure changed."""
    diff = [f"{name} {w}" for name, w in chg.structures(geom, base)]
    was = [(x.name, x.edited) for x in base.structures]
    now = [(x.name, x.edited) for x in geom.structures]
    dated = {n for (n, a), (_, b) in zip(was, now) if a != b}
    if [n for n, _ in was] != [n for n, _ in now] or len(dated) != len(diff):
        diff += [f"{n} removed" for n, _ in was if n not in dict(now)]
        print(f"  Structure tables not copied, HEC-RAS has to compute them: {', '.join(diff)}")
        return False
    n = sum(x.table is not None for x in base.structures)
    if n:
        geom_io.write_structures(geom.path, base.path)
        print(f"  {n} structure tables copied from {base_name}"
              + (f"; HEC-RAS will recompute the edited ones: {', '.join(sorted(dated))}" if diff else ""))
    return not diff


COMMANDS = {"read": [read], "summary": [summary], "check": [check], "changes": [changes],
            "compute": [compute], "save": [save]}


def run(s):
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd != "all" and cmd not in COMMANDS:
        raise SystemExit(f"Unknown command {cmd}; choose from {', '.join(COMMANDS)}, all")
    paths = cfg.resolve(s)
    t = perf_counter()
    geom = geom_io.read_geometry(geom_io.geometry_path(paths.prj, s.get("GEOM")))
    geom.read_s = perf_counter() - t
    steps = COMMANDS.get(cmd) or [read, summary, check] + ([changes, compute] if s.get("BASE") else [])
    for step in steps:
        step(s, paths, geom)
