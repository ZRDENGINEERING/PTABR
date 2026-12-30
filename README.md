# ptabr

The purpose of PTABR is to reduce compute time. HEC-RAS property tables take time
to build, and a small edit can mean building all of them again. PTABR finds the 2D cells and
faces that changed, computes only their tables, keeps the rest, and saves them to the geometry
file so the full HEC-RAS run can skip that step.

**Back up your model first.** `save` and `run` write into the geometry files in place, and `run`
replaces the plan's results.

`run` does the whole job for one plan: it updates the mesh for your edits, saves the tables PTABR
can make, starts your installed HEC-RAS on that plan only, and reports whether HEC-RAS kept the
mesh and tables. HEC-RAS builds what PTABR does not: first tables, changes that affect the whole
area, and new or edited structures. The base geometry's plan is not run again while its results are
up to date.

Mesh edits: move, add or delete breaklines, or move computation points, save the geometry, and use
`run`. Only the points along the changed stretch and the cells around them are replaced, in the
geometry file itself. If the edit reaches the cells at a structure, or the perimeter changed,
HEC-RAS builds the whole mesh and all tables from the new points. Edited refinement regions do not
change the points. This step needs [MESHR](https://github.com/ZRDENGINEERING/MESHR), in a folder
beside this one or named in `MESHR_DIR`.

Times are added to `timings.csv` (tables) and `runs.csv` (HEC-RAS runs) in the output folder.

# Setup

Windows, Python 3.12 and HEC-RAS 7.0.2. Install the packages in
[requirements.txt](requirements.txt), and those of MESHR for mesh edits.

1. In `src/`, copy `main_ptabr.example.py` to `main_ptabr.py`. Git ignores your copy.
2. Set `RAS_PRJ`, `GEOM` (the edited geometry) and `BASE` (a geometry whose tables HEC-RAS has
   built, with the same terrain, land cover and table settings).
3. Close HEC-RAS and run `python main_ptabr.py <command>`:

| Command | What it does | Writes to the model |
|---|---|---|
| `read` | shows both geometries side by side | no |
| `summary` | statistics to Excel and GeoPackage | no |
| `check` | are the tables complete and current? | no |
| `changes` | what differs from `BASE` | no |
| `save` | computes the changed tables and saves them | geometry |
| `run` | updates the mesh, saves the tables, runs the plan in HEC-RAS | geometry and results |

The VS Code launch entries run the same commands; set the Python path in them to yours.

# Accuracy and limits

PTABR follows HEC's published methods, not its code, so its tables are close to HEC-RAS's but not
identical. Let HEC-RAS build the tables for final results.

- Manning's n can differ on faces that cross the edge of a land cover polygon.
- With composite classification values in cells, n and percent impervious are averages over the
  cell's area and can differ from HEC-RAS's.
- Infiltration values, percent impervious values set in the geometry, and most terrain
  modifications are not supported. Those tables are left to HEC-RAS.

# HEC-RAS

PTABR is independent. It is not made, endorsed or supported by the U.S. Army Corps of Engineers
or its Hydrologic Engineering Center (HEC), and it contains no HEC software. The table methods come
from HEC's published manuals and open literature as cited in the code. PTABR reads and writes only
your own model files. To run HEC-RAS you need your own copy, under its own terms.

# License

MIT, see [LICENSE](LICENSE).
