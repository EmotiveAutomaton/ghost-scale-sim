"""Supervised continuation with one independent capsule per registered comparison."""
from importlib import import_module
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

import psutil

from ghostscale.validation.soundingline.v35.protocol import (
    CUTOFF, DOC, LOCAL, OUT, PHASES, SRC, admit, digest, encode, now, read, write)
from runners.run_v35 import ledger, payload, priority, receipt, slot

HOME = Path(__file__).resolve().parents[1]
STORE = OUT / "continuation"
JOBS = {
    "pricing_r1": ("world", "rates", "pricing"),
    "precision": ("b", "exact", "reversal"),
    "readiness": ("world",),
    "reciprocity": (),
    "benchmark": ("world", "rates", "persistence"),
}
BASE = "7c3fe3940c0a1b6e87d6d66d5d77ae99a9c83413"



def sources():
    paths = [DOC / name for name in ("PACKET.md", "README.md", "DESIGN_CHECK.md", JOB.upper() + "_PLAN.md")]
    paths += [SRC / (s + ".py") for s in ("__init__", JOB, "protocol", "stats", *JOBS[JOB])]
    paths += [Path("runners/run_v35.py"), Path("runners/run_v35_followup.py")]
    if JOB == "pricing_r1":
        paths += [DOC / "PRICING_PLAN.md"]
    return {p.as_posix(): digest(p) for p in paths}


def worker(phase, uid):
    priority()
    root = Path("..")
    assert phase in PHASES and __debug__ and Path.cwd() == HOME and sources() == read(root / "pins.json")
    from threadpoolctl import threadpool_info
    model = import_module("ghostscale.validation.soundingline.v35." + JOB)
    assert Path(model.__file__).resolve().is_relative_to(HOME)
    start = time.perf_counter()
    if phase == "check":
        data = model.controls()
    elif phase == "verify":
        assert receipt(root, "primary")["aggregate"] == receipt(root, "replay")["aggregate"]
        data = model.verify(payload(root, "primary"))
    else:
        data = model.measure("pilot" if phase == "pilot" else "primary")
        if phase == "pilot":
            assert data["opportunities"]["enriched"] >= .25
            model.verify(data)
    pools = [v["num_threads"] for v in threadpool_info()]
    assert pools and min(pools) == max(pools) == 1 and os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    assert sources() == read(root / "pins.json")
    write(root / uid / "data.json", data, new=True)
    write(root / uid / "done.json", dict(id=uid, phase=phase, cpu=time.process_time(), pid=os.getpid(),
          seconds=time.perf_counter()-start, pins=digest(root / "pins.json"), priority="below normal",
          pools=pools, gpu=False, aggregate=digest(root / uid / "data.json")), new=True)


def dispatch(phase, pins):
    if receipt(ROOT, phase):
        return
    if (LOCAL / "STOP").exists() or list((LOCAL / "cost").glob(JOB + "_" + phase + "_*.json")):
        raise RuntimeError("pause or outstanding attempt")
    budget = ledger()
    account = "protected" if phase in ("replay", "verify") else "repairs"
    if phase in PHASES[:3] and (time.time() + 3100 >= CUTOFF["science"] or
                               budget["protected"] + 1250 >= 72000 or budget.get("repairs", 0.) + 1820 >= 43200):
        raise RuntimeError("insufficient reserve")
    admit(time.time(), 605, budget, account, phase, shutil.disk_usage(LOCAL).free)
    uid = JOB + "_" + phase + "_" + uuid.uuid4().hex[:12]
    dest = ROOT / uid
    dest.mkdir()
    record = LOCAL / "cost" / (uid + ".json")
    status = dict(id=uid, job=JOB, controller=os.getpid(), phase=phase,
                  account=account, state="reserved", charged=605, started=now(), gear=1)
    write(record, status, new=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONNOUSERSITE="1")
    for name in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "NUMBA", "BLIS"):
        env[name + "_NUM_THREADS"] = "1"
    args = [sys.executable, "-B", "-m", "runners.run_v35_followup", JOB, phase, uid]
    flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0
    start = time.monotonic()
    with (dest / "worker.log").open("xb") as log:
        p = subprocess.Popen(args, env=env, cwd=ROOT / "source", creationflags=flags,
                             stdout=log, stderr=subprocess.STDOUT)
        status.update(pid=p.pid, created=psutil.Process(p.pid).create_time())
        write(record, status)
        while p.poll() is None:
            write(LOCAL / "STATUS.json", dict(**status, heartbeat=now()))
            if time.monotonic() - start >= 600 or (LOCAL / "STOP").exists():
                p.terminate()
                p.wait()
                break
            try:
                p.wait(timeout=4)
            except subprocess.TimeoutExpired:
                pass
    elapsed = time.monotonic() - start
    if p.returncode or not (dest / "done.json").exists():
        status.update(state="failed", finished=now(), charged=min(605, elapsed+5))
        write(record, status)
        write(LOCAL / "STATUS.json", status)
        raise RuntimeError((dest / "worker.log").read_text(errors="replace")[-1600:] or "worker stopped")
    r = read(dest / "done.json")
    assert r["id"] == uid and r["aggregate"] == digest(dest / "data.json") and pins == sources()
    write(ROOT / (phase + ".json"), r, new=True)
    status.update(state="complete", finished=now(), elapsed=elapsed, charged=r["cpu"]+2, worker_pid=r["pid"])
    write(record, status)
    write(LOCAL / "STATUS.json", status)
    print(JOB, phase, "CPU", r["cpu"], "pools", r["pools"], flush=True)


def run():
    priority()
    assert __debug__ and HOME == Path.cwd()
    with slot(LOCAL):
        ledger()
        if any(read(f)["state"] == "reserved" for f in (LOCAL / "cost").glob("*.json")):
            raise RuntimeError("unresolved prior reservation")
        pins = sources()
        snap = ROOT / "source"
        if not (ROOT / "pins.json").exists():
            for name in pins:
                (snap / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(name, snap / name)
            for package in ("runners", "ghostscale", "ghostscale/validation", "ghostscale/validation/soundingline"):
                (snap / package / "__init__.py").touch()
            write(ROOT / "pins.json", pins, new=True)
        assert read(ROOT / "pins.json") == pins and all(digest(snap / f) == h for f, h in pins.items())
        for phase in PHASES:
            dispatch(phase, pins)
            receipt(ROOT, phase)
        assert receipt(ROOT, "primary")["aggregate"] == receipt(ROOT, "replay")["aggregate"]
        records = [receipt(ROOT, key) for key in PHASES]
        keys = ("phase", "aggregate", "cpu", "seconds", "pools", "gpu", "priority")
        v = dict(job=JOB, base=BASE, verified=True, gear=1, source=pins, check=payload(ROOT, "check"),
                 verification=payload(ROOT, "verify"), phases=[{k:r[k] for k in keys} for r in records])
        for label, obj in (("CELLS", payload(ROOT, "primary")), ("VALIDITY", v)):
            path = STORE / f"{JOB}_{label}.json"
            if path.exists():
                assert path.read_bytes() == encode(obj)
            else:
                write(path, obj, new=True)
        print("Complete", ledger(), flush=True)


if __name__ == "__main__":
    if not sys.argv[1:] or sys.argv[1] not in JOBS:
        raise SystemExit("specify a registered job")
    JOB = sys.argv[1]
    ROOT = LOCAL / "continuation" / JOB
    if len(sys.argv) == 2:
        run()
    elif len(sys.argv) == 4:
        worker(*sys.argv[2:])
    else:
        raise SystemExit("specify a single job")
