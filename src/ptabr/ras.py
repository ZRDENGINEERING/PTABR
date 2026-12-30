"""Runs one plan in the user's own installed copy of HEC-RAS, through its command line only.

HEC-RAS 7.0.2 computes every plan the project file lists, whatever plan the command names
(tested), so the project lists only the wanted plan while it runs and is then put back."""

import csv
import os
import re
import subprocess
import time
from pathlib import Path

HOME = Path(r"C:\Program Files (x86)\HEC\HEC-RAS")
PROGRAMS = re.compile(r"(ras|rasmapper|rasprocess|rasplotdriver|rassteady\w*|rasunsteady\w*|rasgeompreprocess\w*)\.exe", re.I)


def find_exe(path=None):
    """RAS_EXE, else the newest installed version."""
    if path:
        found = [Path(path)]
    else:
        found = sorted(HOME.glob("*/Ras.exe"), key=lambda p: [int(x) for x in re.findall(r"\d+", p.parent.name)])
    if not found or not found[-1].is_file():
        raise SystemExit(f"HEC-RAS not found: {path or HOME}; set RAS_EXE")
    return found[-1]


def running():
    """Names of the HEC-RAS programs that are open."""
    out = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True).stdout
    return sorted({r[0] for r in csv.reader(out.splitlines()) if r and PROGRAMS.fullmatch(r[0])})


def _read(path):
    with open(path, encoding="latin-1", newline="") as f:     # keeps line ends and every character
        return f.read()


def _write(path, t):
    with open(path, "w", encoding="latin-1", newline="") as f:
        f.write(t)


def _values(t, key):
    return re.findall(rf"^{key}=([^\r\n]*?)\s*$", t, re.M)


def pick_plan(prj, geom_id, plan=None):
    """PLAN, else the one plan that uses the geometry."""
    restore(prj)
    plans = {}
    for p in _values(_read(prj), "Plan File"):
        path = prj.with_suffix("." + p)
        if path.is_file():
            plans[p] = (_values(_read(path), "Geom File") or [""])[0]
    if plan:
        if plan not in plans:
            raise SystemExit(f"Plan {plan} is not in {prj.name}; it has {', '.join(plans) or 'none'}")
        if plans[plan] != geom_id:
            raise SystemExit(f"Plan {plan} uses {plans[plan]}, not {geom_id}")
        return plan
    mine = [p for p, g in plans.items() if g == geom_id]
    if len(mine) != 1:
        raise SystemExit(f"{len(mine)} plans use {geom_id}{': ' + ', '.join(mine) if mine else ''}; "
                         f"{'set PLAN' if mine else 'add one in HEC-RAS'}")
    return mine[0]


def flow_file(prj, plan):
    return prj.with_suffix("." + (_values(_read(prj.with_suffix("." + plan)), "Flow File") or ["none"])[0])


def _full(prj):
    return prj.with_name(prj.name + ".ptabr")


def restore(prj):
    """Put back the full project file if an earlier run was cut off before it could."""
    if _full(prj).is_file():
        if len(_values(_read(prj), "Plan File")) <= 1:
            os.replace(_full(prj), prj)
            print(f"  {prj.name}: plan list restored after an interrupted run")
        else:
            _full(prj).unlink()


def run_plan(exe, prj, plan):
    """Seconds the run took. Ctrl+C stops HEC-RAS and still restores the project file."""
    found = running()
    if found:
        raise SystemExit(f"HEC-RAS is open ({', '.join(found)}). Close it and rerun.")
    t = _read(prj)
    one = "".join(x for x in t.splitlines(keepends=True)
                  if not x.startswith("Plan File=") or x.strip() == f"Plan File={plan}")
    one = re.sub(r"^Current Plan=[^\r\n]*", f"Current Plan={plan}", one, flags=re.M)
    _write(_full(prj), t)
    start = time.perf_counter()
    try:
        _write(prj, one)
        # the paths need their quotes: without them HEC-RAS only opens its window
        p = subprocess.Popen(f'"{exe}" -c "{prj}" "{prj.with_suffix("." + plan)}"')
        try:
            p.wait()
        except KeyboardInterrupt:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            raise SystemExit("Stopped. The plan has no finished results.")
        took = time.perf_counter() - start
        for _ in range(60):                     # its helper programs close a little later
            if not running():
                break
            time.sleep(0.5)
        return took
    finally:
        os.replace(_full(prj), prj)


def finished(messages):
    return ("Complete Process" in messages and "Error with program" not in messages
            and "stopped by the user" not in messages)


def outcome(messages):
    """What the compute messages say: table lines, table seconds, simulation time, volume error."""
    def first(pattern):
        m = re.search(pattern, messages)
        return m.group(1).strip() if m else ""
    lines = [x.strip() for x in messages.splitlines() if re.search(r"property tables|association tables|tables complete", x, re.I)]
    return {"tables": lines,
            "built": [x for x in lines if "2D Flow Area" in x and "current" not in x],
            "table s": round(sum(float(x) for x in re.findall(r"tables complete ([\d.]+) sec", messages)), 1),
            "simulation": first(r"Unsteady Flow Computations[ \t]+([\d:<]+)[ \t]*[\r\n]"),
            "volume error %": first(r"Volume Accounting Error as percentage:\s*([\d.Ee+-]+)")}
