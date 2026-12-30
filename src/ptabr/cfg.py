"""Paths: which model to open and where outputs go. No table logic here."""
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Paths:
    prj: Path       # model project file (.prj)
    out_dir: Path   # Excel output folder
    gpkg: Path      # map layers


def resolve(s):
    """RAS_PRJ given: outputs go beside the model. RAS_PRJ None: paths come from the
    shared project config (zrdcfg, found through CFG_DIR)."""
    if s.get("RAS_PRJ"):
        prj = Path(s["RAS_PRJ"])
        if not prj.is_file():
            raise SystemExit(f"Model project not found: {prj}")
        out = prj.parent / "PTABR"
        gpkg = out / "ptabr.gpkg"
    else:
        prj, out, gpkg = _from_project(s)
    out = Path(s.get("OUT_DIR") or out)
    return Paths(prj, out, Path(s.get("GPKG") or gpkg))


def _from_project(s):
    if not s.get("CFG_DIR"):
        raise SystemExit("Set RAS_PRJ, or CFG_DIR to use the project config")
    sys.path.insert(0, str(s["CFG_DIR"]))
    from zrdcfg import ProjectCfg # pyright: ignore[reportMissingImports]

    class PtabrCfg(ProjectCfg):
        def build_paths(self):
            self.path_ras = Path(self.path_proj) / "04 ENGR" / "HECRAS"
            self.path_gpkg = Path(self.path_gis) / "03 VECTOR" / f"{self.proj_num}_ZRD.gpkg"

    cfg = PtabrCfg(proj_name=s.get("PROJECT"))
    found = [p for p in cfg.path_ras.glob("*.prj") if _is_model(p)]
    if len(found) != 1:
        raise SystemExit(f"{len(found)} model projects in {cfg.path_ras}; set RAS_PRJ to pick one")
    return found[0], cfg.path_ras / "PTABR", cfg.path_gpkg


def _is_model(p):
    """A .prj is also a projection file; the model's starts with 'Proj Title='."""
    with open(p, encoding="utf-8", errors="replace") as f:
        return f.readline().startswith("Proj Title=")
