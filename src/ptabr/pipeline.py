"""Commands: read, summary, check, changes, save, run, and all (every step but save and run).
save adds a row to timings.csv in the output folder, run to runs.csv."""

import csv
import sys
from datetime import datetime
from time import perf_counter

import numpy as np

from . import assemble, cfg, changes as chg, checks, geom_io, landcover, mesh, ras, remesh, report, tables_2d, terrain
from .geom_io import LetRas


def _book(paths, geom):
    return paths.out_dir / f"{geom.path.name[:-4]}_ptabr.xlsx"


def read(s, paths, geom):
    """Stats of BASE and GEOM side by side."""
    shown = [("GEOM", geom)]
    if s.get("BASE"):
        path = geom_io.geometry_path(paths.prj, s["BASE"])
        if path != geom.path:
            shown.insert(0, ("BASE", geom_io.read_geometry(path)))

    def line(label, values):
        print(f"  {label:<37}" + "".join(f"{v:<34}" for v in values).rstrip())

    print(paths.prj)
    line("", [f"{what} {g.path.name[:-4].rsplit('.', 1)[1]}" for what, g in shown])
    line("Title", [g.attrs.get("Title") or "-" for _, g in shown])
    line("Structures", [f"{len(g.structures)}, {sum(x.table is not None for x in g.structures)} with tables"
                        for _, g in shown])
    for name in dict.fromkeys(a.name for _, g in shown for a in g.areas):
        print(f"  2D area {name}")
        stats = [next((report.area_stats(a, s["ROUND"]) for a in g.areas if a.name == name), {}) for _, g in shown]
        for label in dict.fromkeys(k for x in stats for k in x):
            line("  " + label, [x.get(label, "-") for x in stats])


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


def _add_row(log, row):
    log.parent.mkdir(parents=True, exist_ok=True)
    new = not log.is_file()
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", *row])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), *row.values()])


def _log_time(paths, geom, base, command, done, marks):
    """marks: perf_counter at the start, after compare, after compute and at the end."""
    compare, work, finish = np.diff(marks)
    _add_row(paths.out_dir / "timings.csv", {
        "geometry": geom.path.name, "base": base.path.name, "command": command,
        "cells": sum(a.n_cells for a in geom.areas), "faces": sum(a.n_faces for a in geom.areas),
        "cells computed": sum(len(c.cells) for c in done.values()),
        "faces computed": sum(len(c.faces) for c in done.values()),
        "read and compare s": round(compare, 1), "compute s": round(work, 1), "write s": round(finish, 1),
        "total s": round(marks[-1] - marks[0], 1)})
    print(f"  Time: read and compare {compare:.1f} s, compute {work:.1f} s, write {finish:.1f} s, "
          f"total {marks[-1] - marks[0]:.1f} s")


def _changed(s, paths, geom):
    """Base geometry, and what changed from it in each 2D area."""
    if not s.get("BASE"):
        raise LetRas("Set BASE to the geometry to compare with, e.g. \"g01\"")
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


def _compute(geom, found, olds, related):
    ground = terrain.for_geometry(geom)
    for a in geom.areas:
        c = found[a.name]
        touched = terrain.not_applied(geom, mesh.Shapes(a), np.flatnonzero(c.cells != "unchanged").tolist(),
                                      np.flatnonzero(c.faces != "unchanged").tolist())
        if touched:
            raise LetRas(f"{a.name}: changed cells or faces touch terrain modifications PTABR does not apply "
                             f"({'; '.join(touched)}). Let the model software compute this geometry.")
    done = {a.name: tables_2d.compute(a, found[a.name], ground, landcover.for_area(geom, a),
                                      landcover.impervious(geom, a, olds[a.name], related[a.name]))
            for a in geom.areas}
    print(f"  {sum(len(c.cells) for c in done.values()):,} cells and "
          f"{sum(len(c.faces) for c in done.values()):,} faces computed")
    return done


def save(s, paths, geom):
    """Compute the changed tables, add the unchanged ones from the base, and write them into
    the geometry file, marked current. Stops before writing if an input differs."""
    marks = [perf_counter() - geom.read_s]
    base, found = _changed(s, paths, geom)
    if base.path == geom.path:
        raise LetRas("BASE and GEOM are the same geometry; nothing saved")
    why = [r for c in found.values() for r in c.reasons]
    olds = {b.name: b for b in base.areas}
    why += [f"{b.name}: base tables are incomplete" for b in base.areas if not (b.cell_ok.all() and b.face_ok.all())]
    if why:
        raise LetRas("Not saved, because the base tables were made from different inputs:\n  " + "\n  ".join(why))
    marks.append(perf_counter())
    related = {a.name: geom_io.read_related(base.path, a.name) for a in geom.areas}
    done = _compute(geom, found, olds, related)
    marks.append(perf_counter())
    ready = {a.name: assemble.arrays(a, olds[a.name], related[a.name], found[a.name], done[a.name]) for a in geom.areas}
    kept = _save_structures(geom, base, s["BASE"])
    for name, arrays in ready.items():
        geom_io.write_tables(geom.path, name, base.path, arrays, () if kept else ("Connection Profile Hash",))
        c = found[name]
        print(f"  {name}: saved {int((c.cells == 'unchanged').sum()):,} cells and "
              f"{int((c.faces == 'unchanged').sum()):,} faces from {s['BASE']}, the rest computed")
    print(f"  {geom.path}")
    _log_time(paths, geom, base, "save", done, marks + [perf_counter()])


def _save_structures(geom, base, base_name):
    """Structure tables do not depend on the mesh, so all that still apply are kept. HEC-RAS
    computes the rest: new structures, which have no table, and edited ones, whose old table
    carries an older edit date. A structure that differs without a new edit date loses its
    table. True if no structure changed."""
    diff = dict(chg.structures(geom, base))
    was = {x.name: x for x in base.structures}
    keep = [x.name for x in geom.structures if x.name in was and was[x.name].table is not None
            and (x.name not in diff or x.edited != was[x.name].edited)]
    if keep:
        geom_io.write_structures(geom.path, base.path, keep)
        print(f"  {len([n for n in keep if n not in diff])} structure tables copied from {base_name}")
    if diff:
        print(f"  Structures left for HEC-RAS to compute: {', '.join(diff)}")
    return not diff and len(was) == len(geom.structures)


def _tables_ready(geom):
    return all(a.cell_ok.all() and a.face_ok.all() and geom_io.mesh_current(a) for a in geom.areas) and not any(
        r[2] == checks.FAIL for r in checks.inputs(geom) if r[0] in {a.name for a in geom.areas})


def _up_to_date(paths, geom, plan):
    """True if the plan's saved results finished and nothing they were made from has changed."""
    last = geom_io.plan_run(geom, plan)
    if last is None or not ras.finished(last.messages) or last.geom_time != geom.attrs.get("Geometry Time"):
        return False
    texts = [geom.path.with_suffix(""), paths.prj.with_suffix("." + plan), ras.flow_file(paths.prj, plan)]
    return (all(p.is_file() and datetime.fromtimestamp(p.stat().st_mtime) <= last.started for p in texts)
            and _tables_ready(geom) and all(geom_io.same_tables(a, last.path) for a in geom.areas))


def _data_errors(paths, plan, started):
    """What HEC-RAS wrote about errors in the model data during this run."""
    f = paths.prj.with_suffix(f".{plan}.data_errors.txt")
    if not f.is_file() or datetime.fromtimestamp(f.stat().st_mtime) < started.replace(microsecond=0):
        return ""
    return "\n  ".join(x.rstrip() for x in f.read_text(encoding="latin-1").splitlines() if x.strip())


def run_ras(s, paths, geom):
    """Update the mesh for edited breaklines and points, fill in the tables with PTABR where it can, then compute the geometry's plan in HEC-RAS,
    which builds whatever is still missing. Only that plan runs. The base's finished results
    are not run again."""
    exe = ras.find_exe(s.get("RAS_EXE"))
    geom_id = geom.path.name[:-4].rsplit(".", 1)[1]
    plan = ras.pick_plan(paths.prj, geom_id, s.get("PLAN"))
    if s.get("BASE") == geom_id and _up_to_date(paths, geom, plan) and not s.get("RERUN"):
        print(f"  {plan} is the base and its results are up to date, not run. Set RERUN = True to run it anyway.")
        return
    found = ras.running()
    if found:
        raise SystemExit(f"HEC-RAS is open ({', '.join(found)}). Close it and rerun.")
    stray = geom_io.stray_reference_lines(geom)
    if stray:
        raise SystemExit(f"Not run: HEC-RAS crashes on reference lines outside the 2D area. "
                         f"Delete from {geom.path.name[:-4]}: {', '.join(stray)}")
    if remesh.update(s, paths, geom):
        t = perf_counter()
        geom = geom_io.read_geometry(geom.path)
        geom.read_s = perf_counter() - t
    if any(geom_io.mesh_current(a) is False for a in geom.areas):
        print("  HEC-RAS will build the mesh and its tables")
    elif not _tables_ready(geom):
        try:
            save(s, paths, geom)
        except LetRas as e:
            print(f"  Tables left to HEC-RAS. {e}")
            for a in geom.areas:
                if not (a.cell_ok.all() and a.face_ok.all()):
                    geom_io.clear_tables(geom.path, a.name)
    before = geom_io.read_geometry(geom.path)
    print(f"  HEC-RAS is computing {plan}", flush=True)
    started = datetime.now()
    took = ras.run_plan(exe, paths.prj, plan)
    try:
        after = geom_io.read_geometry(geom.path)
    except SystemExit as e:
        raise SystemExit(f"HEC-RAS did not build the mesh. {e}\n  {_data_errors(paths, plan, started)}")
    result = geom_io.plan_run(after, plan)
    if result is None or result.started < started.replace(microsecond=0) or not ras.finished(result.messages):
        said = result.messages if result else geom_io.messages(paths.prj.with_suffix(f".{plan}.hdf"))
        tail = "\n  ".join(x for x in said.splitlines()[-25:] if x.strip())
        raise SystemExit(f"{plan} did not finish in HEC-RAS after {took:.0f} s\n  {tail}\n  "
                         + _data_errors(paths, plan, started))
    said = ras.outcome(result.messages)
    kept = not said["built"] and all(np.array_equal(a.data[k], b.data[k], equal_nan=True) if a.data[k] is not None else False
               for a, b in zip(before.areas, after.areas) for k in geom_io.TABLES)
    if kept:
        print("  HEC-RAS kept the mesh tables")
    else:
        print("  HEC-RAS built mesh tables:\n    " + "\n    ".join(said["tables"]))
    print(f"  Time: tables {said['table s']} s, simulation {said['simulation']}, whole run {took:.0f} s; "
          f"volume error {said['volume error %']}%\n  {result.path}")
    _add_row(paths.out_dir / "runs.csv", {
        "plan": plan, "geometry": geom.path.name, "mesh tables": "kept" if kept else "built by HEC-RAS",
        "HEC-RAS tables s": said["table s"], "simulation": said["simulation"], "whole run s": round(took, 1),
        "volume error %": said["volume error %"]})


COMMANDS = {"read": [read], "summary": [summary], "check": [check], "changes": [changes],
            "save": [save], "run": [run_ras]}


def run(s):
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd != "all" and cmd not in COMMANDS:
        raise SystemExit(f"Unknown command {cmd}; choose from {', '.join(COMMANDS)}, all")
    paths = cfg.resolve(s)
    t = perf_counter()
    geom = geom_io.read_geometry(geom_io.geometry_path(paths.prj, s.get("GEOM")))
    geom.read_s = perf_counter() - t
    steps = COMMANDS.get(cmd) or [read, summary, check] + ([changes] if s.get("BASE") else [])
    for step in steps:
        step(s, paths, geom)
