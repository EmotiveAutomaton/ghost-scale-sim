"""Run a single addendum family in two separate snapshots of the same inputs."""
import argparse
from importlib import import_module
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

from ghostscale.validation.soundingline.v34.sweep.plan import (
    FACTORS, LIMIT, LINES, ORDER, RESULTS, VERSION, grid, values)
from runners.run_v34 import V, digest, save

OUT = RESULTS / "sweep"
LOCAL = Path("../.local/v34-sweep")
CODE = V / "sweep"
LANES = ("original", "replay")
SECONDS = 1800


def sources(f):
    paths = [VERSION / p for p in ("PACKET.md", "SWEEP_ADDENDUM.md", "SWEEP_LIST.md", "README.md")]
    paths += [Path("runners/run_v34_sweep.py"), Path("runners/run_v34.py"),
              V / "__init__.py", V / "core.py", CODE / "__init__.py", CODE / "plan.py",
              CODE / f"{f.lower()}.py", RESULTS / f"{f}_CELLS.json", RESULTS / f"{f}_VALIDITY.json"]
    if f in "EFG":
        paths += [V.parent / "v33/agents.py", CODE / "policy.py"]
    if f == "F":
        paths += [V / "family_f.py", V / "learn.py"]
    if f == "I":
        paths.append(V / "family_i.py")
    return {p.as_posix(): digest(p) for p in paths}


def registered(f):
    v = json.loads((RESULTS / f"{f}_VALIDITY.json").read_bytes())
    path = RESULTS / f"{f}_CELLS.json"
    assert v["verified"] and v["full_replay"] and v["aggregate"] == digest(path)
    return json.loads(path.read_bytes())


def measure(f):
    from ghostscale.validation.soundingline.v34 import core
    mod = import_module("ghostscale.validation.soundingline.v34.sweep." + f.lower())
    assert all(Path(m.__file__).resolve().is_relative_to(Path.cwd()) for m in (mod, core))
    old = registered(f)
    base = values(f)
    lines = LINES[f].split()
    mod.controls()
    anchor = mod.cell(base, lines)
    mod.match(anchor, old)
    words = {line: old["registrations"][line] for line in lines}
    assert all(anchor[line]["met"] == words[line] for line in lines)
    rows = []
    for name, direction, value, use in grid(f):
        result = mod.cell({**base, name: value}, use)
        assert set(result) == set(use)
        rows.append(dict(name=name, direction=direction, value=value, lines=result))
    assert core.ERR and core.SEEDS and all(len(set(v)) == 20 for v in core.SEEDS.values())
    assert set(FACTORS[f]) == {r["name"] for r in rows}
    return dict(family=f, worlds=20, registered=words, anchor=anchor, cells=rows), dict(
        trace=core.TRACE.hexdigest(), errors=core.ERR, seeds=core.SEEDS)


def worker(f, lane):
    expected = json.loads(Path("../source.json").read_bytes())
    if not __debug__ or version("inferactively-pymdp") != "1.0.2" or sources(f) != expected:
        raise RuntimeError("Unexpected source or environment")
    data, checks = measure(f)
    assert sources(f) == expected
    save(Path("..") / (lane + ".json"), data)
    save(Path("..") / (lane + "_checks.json"), checks)
    save(Path("..") / (lane + "_cpu.json"), time.process_time())


def run(f):
    if not __debug__ or Path.cwd() != Path(__file__).resolve().parents[1]:
        raise RuntimeError("Start at the repository root with checks enabled")
    prior = 0
    for earlier in ORDER[:ORDER.index(f)]:
        receipt = json.loads((OUT / f"{earlier}_VALIDITY.json").read_bytes())
        assert receipt["verified"] and (VERSION / f"SWEEP_{earlier}.md").is_file()
        prior += receipt["charge"]
    if (OUT / f"{f}_VALIDITY.json").exists() or (OUT / f"{f}_CELLS.json").exists():
        raise RuntimeError("Preserve existing results. Use a clean checkout to reproduce.")
    if shutil.disk_usage(".").free < 5*2**30 + 128*2**20:
        raise RuntimeError("Insufficient free space")
    past = sorted(LOCAL.glob(f + "-*"))
    # A failed lane with no CPU receipt is charged its full single-thread timeout.
    retry = sum(json.loads(p.with_name(p.stem + "_cpu.json").read_bytes())
                if p.with_name(p.stem + "_cpu.json").exists() else SECONDS
                for attempt in past for p in attempt.glob("*.log"))
    if prior + retry + 2*SECONDS + 180 > LIMIT:
        raise RuntimeError("Insufficient CPU budget")
    folder = LOCAL / f"{f}-{len(past):02d}"
    snap = folder / "source"
    snap.mkdir(parents=True)
    pins = sources(f)
    save(folder / "source.json", pins)
    for name in pins:
        path = snap / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(name, path)
    for pkg in ("runners", "ghostscale", "ghostscale/validation", "ghostscale/validation/soundingline",
                "ghostscale/validation/soundingline/v33"):
        (snap / pkg).mkdir(exist_ok=True, parents=True)
        (snap / pkg / "__init__.py").touch()
    env = os.environ.copy()
    env.update({k+"_NUM_THREADS": "1" for k in ("OMP", "MKL", "OPENBLAS", "NUMEXPR", "NUMBA")})
    flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
    for lane in LANES:
        args = [sys.executable, "-B", "-m", "runners.run_v34_sweep", f, "--lane", lane]
        with (folder / (lane + ".log")).open("xb") as log:
            p = subprocess.run(args, cwd=snap, env=env, creationflags=flags, timeout=SECONDS,
                               stdout=log, stderr=subprocess.STDOUT)
        if p.returncode:
            raise RuntimeError((folder / (lane + ".log")).read_text(errors="replace")[-1800:])
    for suffix in (".json", "_checks.json"):
        assert digest(folder / ("original"+suffix)) == digest(folder / ("replay"+suffix))
    assert pins == sources(f)
    seconds = [json.loads((folder / (lane+"_cpu.json")).read_bytes()) for lane in LANES]
    charge = sum(seconds) + retry + 180
    assert prior + charge < LIMIT
    checks = json.loads((folder / "original_checks.json").read_bytes())
    receipt = dict(verified=True, family=f, full_replay=True, source=pins, cpu=seconds,
                   retry_charge=retry, prior_attempts=len(past), allowance=180, charge=charge,
                   aggregate=digest(folder / "original.json"), **checks)
    data = json.loads((folder / "original.json").read_bytes())
    save(OUT / f"{f}_CELLS.json", data)
    assert digest(OUT / f"{f}_CELLS.json") == receipt["aggregate"]
    save(OUT / f"{f}_VALIDITY.json", receipt)
    print(f, len(data["cells"]), "cells, CPU", seconds, "charged so far", prior+charge, checks["errors"])


if __name__ == "__main__":
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    parser = argparse.ArgumentParser()
    parser.add_argument("family", choices=list(ORDER))
    parser.add_argument("--lane", choices=LANES)
    args = parser.parse_args()
    if args.lane:
        worker(args.family, args.lane)
    else:
        run(args.family)
