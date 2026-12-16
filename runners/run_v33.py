"""Freeze and run one finite V33 stage, with a complete replay and retained draws."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
VERSION = Path("ghostscale/validation/soundingline/v33")
DOC = Path("docs/versions/v33-two-agents")
SETUP_SECONDS = 5  # Includes the initial library import check.


def seal(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False,
                       default=lambda x: x.tolist())+"\n").encode()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    files = [Path("runners/run_v33.py"), DOC/"PACKET.md", DOC/"README.md"]
    files.extend(path.relative_to(ROOT) for path in (ROOT/VERSION).glob("*.py"))
    return {p.as_posix(): digest(ROOT/p) for p in sorted(files)}


def verify_snapshot(stage):
    manifest = json.loads((stage/"SOURCE.json").read_bytes())
    if sources() != manifest or ROOT != stage/"source":
        raise ValueError("Run requires the bound source snapshot")


def execute(stage):
    verify_snapshot(stage)
    import numpy as np
    if version("inferactively-pymdp") != "1.0.2":
        raise ValueError("Unexpected policy library")
    from ghostscale.validation.soundingline.v33 import experiment

    checks = experiment.controls()
    validate = experiment.validate_ab
    if stage.name == "C":
        from ghostscale.validation.soundingline.v33 import windfall
        checks.update(windfall.controls())
        validate = windfall.validate_c
    seal(stage/"CONTROLS.json", encoded(checks))
    hashes = {}
    for phase in ("original", "replay"):
        if stage.name == "C":
            result, traces = windfall.run_c(stage.parent/"AB", phase)
        else:
            result, traces = experiment.run_ab()
        metrics = validate(result, traces)
        path = stage/(phase+".npz")
        with path.open("xb") as f:
            np.savez_compressed(f, **traces)
        summary = stage/(phase+".json")
        seal(summary, encoded(result))
        hashes[phase] = dict(points=digest(path), summary=digest(summary))
        if time.process_time() > float(os.environ["V33_SECONDS"]):
            raise TimeoutError("V33 A–C allocation exhausted")
    if hashes["original"] != hashes["replay"]:
        raise ArithmeticError("Replay differs from original")
    verify_snapshot(stage)
    receipt = dict(stage=stage.name, worlds=20, pairs_per_world=200, replay=hashes,
                   controls=checks, checks=metrics, verified=True, sources=sources(),
                   dependencies={k:version(k) for k in ("inferactively-pymdp","numpy","scipy")},
                   python=sys.version.split()[0], cpu_seconds=time.process_time())
    seal(stage/"VERIFIED.json", encoded(receipt))


def launch(name):
    state = ROOT.parent/".local/v33"
    state.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(state).free < 5*1024**3 + 64*1024**2:
        raise OSError("Insufficient space for retained traces")
    if name == "C" and not (state/"AB/VERIFIED.json").is_file():
        raise ValueError("A and B must pass first")
    used = SETUP_SECONDS + sum(json.loads(p.read_bytes())["charged_seconds"] for p in state.glob("*/CHARGE.json"))
    remaining = 7200-used-10
    if remaining < 60:
        raise TimeoutError("Insufficient remaining A–C budget")
    stage = state/name
    stage.mkdir()
    manifest = sources()
    for relative in manifest:
        seal(stage/"source"/relative, (ROOT/relative).read_bytes())
    seal(stage/"source/runners/__init__.py", b"")
    for parent in VERSION.parents:
        if parent != Path("."):
            seal(stage/"source"/parent/"__init__.py", b"")
    seal(stage/"SOURCE.json", encoded(manifest))
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH=str(stage/"source"),
               V33_SECONDS=str(remaining), CUDA_VISIBLE_DEVICES="")
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    flags = 0
    if os.name == "nt":
        flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW
    start = time.monotonic()
    try:
        subprocess.run([sys.executable,"-B","-m","runners.run_v33",name,"--execute",str(stage)],
                       cwd=stage/"source", env=env, creationflags=flags, check=True, timeout=remaining)
    finally:
        measured = stage/"CPU.json"
        cpu = json.loads(measured.read_bytes())["cpu"] if measured.exists() else time.monotonic()-start
        charge = dict(charged_seconds=cpu+time.process_time(), prior_seconds=used,
                      end=datetime.now(timezone.utc).isoformat())
        seal(stage/"CHARGE.json", encoded(charge))
    verified = json.loads((stage/"VERIFIED.json").read_bytes())
    if digest(stage/"original.json") != verified["replay"]["original"]["summary"]:
        raise ValueError("Changed aggregate")
    verified.update(charge)
    dest = ROOT/"results/v33"
    seal(dest/(name+"_CELLS.json"), (stage/"original.json").read_bytes())
    seal(dest/(name+"_VALIDITY.json"), encoded(verified))
    print(verified["checks"], charge)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("AB", "C"))
    parser.add_argument("--execute", type=Path)
    args = parser.parse_args()
    if args.execute:
        try:
            execute(args.execute)
        except Exception:
            seal(args.execute/"FAILURE.txt", traceback.format_exc().encode())
            raise
        finally:
            seal(args.execute/"CPU.json", encoded({"cpu":time.process_time()}))
    else:
        launch(args.name)
