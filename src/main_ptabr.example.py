"""F5 entry point: paths and settings only. Copy to main_ptabr.py and edit the copy.
Command (launch.json arg): read, summary, check, changes, compute, save, all.
save writes tables into GEOM; the others only read the model."""
from ptabr.pipeline import run

RAS_PRJ = r"C:\path\to\model.prj"   # None = find the model through the project config
GEOM = None             # e.g. "g01"; None = the current plan's geometry
BASE = None             # geometry that changes and compute compare with, e.g. "g02"
OUT_DIR = None          # None = PTABR folder beside the model
GPKG = None             # None = <OUT_DIR default>\ptabr.gpkg, or the project .gpkg with the project config

CFG_DIR = None          # folder holding zrdcfg.py; used only when RAS_PRJ is None
PROJECT = None          # project name for the config; None = its current project

CHECKS = ["exists", "ras_status", "inputs"]
ROUND = {"elevation": 0.1, "area": 1, "n": 0.001, "coordinate": 0.01}
LIST_OVER = 0.01        # compute lists differences from the saved tables above this share
DEBUG = False           # True = print every check row

if __name__ == "__main__":
    run(globals())
