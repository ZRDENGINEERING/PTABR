# ptabr

The purpose of PTABR is to reduce unnecessary compute time. HEC-RAS property tables take time
to build, and a small edit can mean building all of them again. PTABR finds the 2D cells and
faces that changed, computes only their tables, keeps the rest, and saves them to the geometry
file so the full HEC-RAS run can skip that step.

`compute` and `save` add their times to `timings.csv` in the output folder.

# License

MIT, see [LICENSE](LICENSE).
