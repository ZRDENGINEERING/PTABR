"""Commands: read, summary, check, changes, compute, save, and all (every step but save)."""
import sys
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
    t = perf_counter()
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
          f"{sum(len(c.faces) for c in done.values()):,} faces computed in {perf_counter() - t:.1f} s")
    return done


def compute(s, paths, geom):
    """Tables for the changed cells and faces, compared with the ones in the geometry file.
    Nothing is saved to the model."""
    _, found = _changed(s, paths, geom)
    done = _compute(geom, found)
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


def save(s, paths, geom):
    """Compute the changed tables, add the unchanged ones from the base, and write them into
    the geometry file, marked current. Stops before writing if an input differs."""
    base, found = _changed(s, paths, geom)
    if base.path == geom.path:
        raise SystemExit("BASE and GEOM are the same geometry; nothing saved")
    why = [r for c in found.values() for r in c.reasons]
    olds = {b.name: b for b in base.areas}
    why += [f"{b.name}: base tables are incomplete" for b in base.areas if not (b.cell_ok.all() and b.face_ok.all())]
    if why:
        raise SystemExit("Not saved, because the base tables were made from different inputs:\n  " + "\n  ".join(why))
    done = _compute(geom, found)
    ready = {a.name: assemble.arrays(a, olds[a.name], geom_io.read_related(base.path, a.name),
                                     found[a.name], done[a.name]) for a in geom.areas}
    kept = _save_structures(geom, base, s["BASE"])
    for name, arrays in ready.items():
        geom_io.write_tables(geom.path, name, base.path, arrays, () if kept else ("Connection Profile Hash",))
        c = found[name]
        print(f"  {name}: saved {int((c.cells == 'unchanged').sum()):,} cells and "
              f"{int((c.faces == 'unchanged').sum()):,} faces from {s['BASE']}, the rest computed")
    print(f"  {geom.path}")


def _save_structures(geom, base, base_name):
    """Structure tables do not depend on the mesh, so they are kept when no structure changed.
    New or edited structures are left to the model software. True if no structure changed."""
    diff = [f"{name} {w}" for name, w in chg.structures(geom, base)]
    diff += [f"{x.name} removed" for x in base.structures if x.name not in {y.name for y in geom.structures}]
    if diff:
        print(f"  Structure tables not copied, HEC-RAS has to compute them: {', '.join(diff)}")
        return False
    n = sum(x.table is not None for x in base.structures)
    if n:
        geom_io.write_structures(geom.path, base.path)
        print(f"  {n} structure tables copied from {base_name}")
    return True


COMMANDS = {"read": [read], "summary": [summary], "check": [check], "changes": [changes],
            "compute": [compute], "save": [save]}


def run(s):
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd != "all" and cmd not in COMMANDS:
        raise SystemExit(f"Unknown command {cmd}; choose from {', '.join(COMMANDS)}, all")
    paths = cfg.resolve(s)
    geom = geom_io.read_geometry(geom_io.geometry_path(paths.prj, s.get("GEOM")))
    steps = COMMANDS.get(cmd) or [read, summary, check] + ([changes, compute] if s.get("BASE") else [])
    for step in steps:
        step(s, paths, geom)
