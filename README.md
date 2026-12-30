# ptabr

The purpose of PTABR is to reduce unnecessary compute time. HEC-RAS property tables take time
to build, and a small edit can mean building all of them again. PTABR finds the 2D cells and
faces that changed, computes only their tables, keeps the rest, and saves them to the geometry
file so the full HEC-RAS run can skip that step.

`run` does the whole job for one plan: it saves the tables PTABR can make, starts your installed
HEC-RAS on that plan only, and reports whether HEC-RAS kept the tables. HEC-RAS builds what PTABR
does not: first tables, changes that affect the whole area, and new or edited structures. The base
geometry's plan is not run again while its results are up to date.

`compute` and `save` add their times to `timings.csv` in the output folder, `run` to `runs.csv`.

# HEC-RAS

PTABR is independent. It is not made, endorsed or supported by the U.S. Army Corps of Engineers
or its Hydrologic Engineering Center (HEC), and it contains no HEC software. The table methods come
from HEC's published manuals and open literature, cited in the code. PTABR reads and writes only
your own model files. To run HEC-RAS you need your own copy, under its own terms.

# License

MIT, see [LICENSE](LICENSE).
