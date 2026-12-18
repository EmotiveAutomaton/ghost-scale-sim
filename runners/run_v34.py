"""Finite V34 stages. Each table requires two independent, identical executions."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parents[1]
V = Path("ghostscale/validation/soundingline/v34")
DOC = Path("docs/versions/v34-fair-rivals")
OUT = Path("results/v34")
LOCAL = Path("../.local/v34")
ORDER = "EFGHI"
LIMIT = 8*3600


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"),
                       default=lambda v: v.tolist()) + "\n").encode()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(encode(obj))


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def inputs(stage):
    paths = [DOC / "PACKET.md", DOC / "README.md", Path("runners/run_v34.py"),
             V / "__init__.py", V / "core.py", V / f"family_{stage.lower()}.py"]
    if stage in "EFG":
        paths.append(V.parent / "v33/agents.py")
    if stage in "EF":
        paths.append(V / "learn.py")
    return {p.as_posix(): digest(p) for p in paths}


def worker(stage, lane):
    from importlib import import_module
    base = ROOT.parent
    if inputs(stage) != json.loads((base / "source.json").read_bytes()) or not __debug__:
        raise RuntimeError("Source mismatch or disabled checks")
    if version("inferactively-pymdp") != "1.0.2":
        raise RuntimeError("Unexpected library")
    module = import_module("ghostscale.validation.soundingline.v34.family_" + stage.lower())
    from ghostscale.validation.soundingline.v34 import core
    if not Path(module.__file__).is_relative_to(ROOT):
        raise RuntimeError("Run outside frozen source")
    data = module.run()
    assert core.ERR and core.SEEDS and core.TRACE.digest() != sha256().digest()
    assert inputs(stage) == json.loads((base / "source.json").read_bytes())
    save(base / (lane + ".json"), data)
    save(base / (lane + "_checks.json"), dict(trace=core.TRACE.hexdigest(), errors=core.ERR, seeds=core.SEEDS))
    save(base / (lane + "_cpu.json"), time.process_time())


def run(stage):
    if ROOT != Path.cwd() or not __debug__:
        raise RuntimeError("Use the repository root and enable checks")
    required = ORDER[:ORDER.index(stage)]
    if any(not (DOC / (k + ".md")).exists() for k in required):
        raise RuntimeError("File the earlier tables first")
    if shutil.disk_usage(ROOT).free < 5*2**30 + 128*2**20:
        raise RuntimeError("Insufficient metadata space")
    base = LOCAL / stage
    if (OUT / (stage + "_VALIDITY.json")).exists():
        raise RuntimeError("Already verified")
    attempts = 0
    while base.exists():
        attempts += 1
        base = LOCAL / f"{stage}-{attempts}"
    snap = base / "source"
    snap.mkdir(parents=True)
    sources = inputs(stage)
    save(base / "source.json", sources)
    for key in sources:
        dest = snap / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(key, dest)
    for package in ("runners", "ghostscale", "ghostscale/validation", "ghostscale/validation/soundingline",
                    "ghostscale/validation/soundingline/v33"):
        (snap / package).mkdir(parents=True, exist_ok=True)
        (snap / package / "__init__.py").touch()
    for k in ("OMP", "OPENBLAS", "NUMEXPR", "NUMBA", "MKL"):
        os.environ[k + "_NUM_THREADS"] = "1"
    prior = sum(json.loads(p.read_bytes())["charge"] for p in OUT.glob("*_VALIDITY.json"))
    # Bound the two passes even on an exception. The last margin pays for checking and rendering.
    if LIMIT - prior < 2*1800 + 120:
        raise RuntimeError("Insufficient CPU reservation")
    flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
    lanes = ("original", "replay")
    for lane in lanes:
        with (base / (lane + ".log")).open("xb") as log:
            subprocess.run([sys.executable, "-B", "-m", "runners.run_v34", stage, "--lane", lane], cwd=snap,
                           creationflags=flags, check=True, timeout=1800, stdout=log, stderr=subprocess.STDOUT)
    for suffix in (".json", "_checks.json"):
        if (base / ("original" + suffix)).read_bytes() != (base / ("replay" + suffix)).read_bytes():
            raise ValueError("Seed replay differs")
    if inputs(stage) != sources:
        raise ValueError("Working source changed")
    seconds = [json.loads((base / (lane + "_cpu.json")).read_bytes()) for lane in lanes]
    receipt = dict(verified=True, family=stage, source=sources, cpu=seconds, charge=sum(seconds)+60+30*attempts,
                   earlier_setup_attempts=attempts,
                   full_replay=True, aggregate=digest(base / "original.json"),
                   **json.loads((base / "original_checks.json").read_bytes()))
    assert prior + receipt["charge"] < LIMIT
    data = json.loads((base / "original.json").read_bytes())
    save(OUT / (stage + "_CELLS.json"), data)
    assert digest(OUT / (stage + "_CELLS.json")) == receipt["aggregate"]
    save(OUT / (stage + "_VALIDITY.json"), receipt)
    print(stage, data["registrations"], "charge", receipt["charge"], "cumulative", prior + receipt["charge"],
          "checks", receipt["errors"])


if __name__ == "__main__":
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=list(ORDER))
    parser.add_argument("--lane", choices=["original", "replay"])
    args = parser.parse_args()
    if args.lane:
        worker(args.stage, args.lane)
    else:
        run(args.stage)
