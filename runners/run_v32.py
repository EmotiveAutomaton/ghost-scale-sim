"""Finite V32 queue using the project's native ownership and CPU accounting."""
import argparse
import ctypes
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from ghostscale.validation.soundingline.v23 import runtime
from ghostscale.validation.soundingline.v23.common import digest, read, write
from ghostscale.validation.soundingline.v27.contract import load_limit
from ghostscale.validation.soundingline.v32.study import fitted_points, question_points, scores, summarize
from ghostscale.validation.soundingline.v32.verify import compare, save_world
from ghostscale.validation.soundingline.v32.worlds import cells, identity
from runners.run_k3_redesign import host_sample
from runners.run_v27 import env_for, frozen_source, verify_source
from runners.watch_v23_events import owner

REPO = Path(__file__).resolve().parents[1]
DOC = Path("docs/versions/v32-the-wrong-model")
LIMIT = 16 * 3600
WORLDS = 20
GIB = 1024**3


def now():
    return datetime.now(timezone.utc)


def prepare(state):
    runtime.below_normal()
    if (state / "ACCEPTANCE.json").exists():
        raise FileExistsError("V32 already has a frozen acceptance")
    tests = read(state / "FIT_SELFTESTS.json")
    checks = tests["checks"]
    if len(checks) != 2 or not all(r["passed"] and digest(REPO/DOC/"preflight"/"ops"/(r["fit"]+".py")) == r["sha256"] for r in checks):
        raise ValueError("Verified supplied fits required")
    excluded = read(state / "excluded/COMPLETE.json")
    if not excluded["passed"]:
        raise ValueError("Excluded checks incomplete")
    storage = read(state.parent / "STORAGE_POLICY.json")
    external = Path(storage["evidence_root"]) / "v32-the-wrong-model"
    # At most ~1.3 GiB of uncompressed points across both passes; allow 4 GiB
    # including failed attempts, fixtures, archives and filesystem overhead.
    if shutil.disk_usage(external.parent).free < (storage["external_admission_floor_gib"]+4)*GIB:
        raise OSError("External evidence volume lacks room")
    if external.exists():
        raise FileExistsError("Existing V32 external output needs reconciliation")
    extra = ["runners/run_v32.py", "runners/run_k3_redesign.py",
             *(p.relative_to(REPO).as_posix() for p in (REPO/DOC).rglob("*") if p.is_file())]
    source = frozen_source(state, extra)
    write(state/"ENVIRONMENT.json", runtime.environment())
    plans = []
    for cell in cells():
        fixture = state/"excluded"/f"{cell['family']}_{cell['days']}"/"RECEIPT.json"
        cost = read(fixture)["cpu_seconds"] * WORLDS
        plans.append(dict(cell=cell, id=identity(cell), projected_cpu_seconds=cost,
                          reservation=math.ceil(max(30., cost*3+30)), fixture_sha256=digest(fixture)))
    write(state/"ROSTER.json", plans)
    external.mkdir()
    acceptance = dict(version="V32", opened=now().isoformat(), gear=2, ceiling_cpu_seconds=LIMIT,
                      source_root=str(source), source_manifest_sha256=digest(source/"SOURCE_MANIFEST.json"),
                      source_archive_sha256=digest(source/"SOURCE.zip"), roster_sha256=digest(state/"ROSTER.json"),
                      environment_sha256=digest(state/"ENVIRONMENT.json"), external=str(external),
                      storage_allowance_bytes=4*GIB, external_floor_bytes=30*GIB, local_floor_bytes=5*GIB,
                      initial_cpu=tests["charged_cpu_seconds"]+excluded["cpu_seconds"]+5+time.process_time(),
                      setup_note="Five seconds conservatively retained for denied pre-fit receipt write.",
                      fit_tests_sha256=digest(state/"FIT_SELFTESTS.json"), checks_sha256=digest(state/"excluded/CONTROLS.json"),
                      worlds=WORLDS, order=["XA","XB","XC"], check_in="queue end; single six-hour fallback if active")
    write(state/"ACCEPTANCE.json", acceptance)
    print(source, flush=True)


def verify(state, a):
    verify_source(a)
    if Path(a["source_root"]).resolve() != REPO:
        raise ValueError("Worker/controller must run in its frozen source")
    if digest(state/"ROSTER.json") != a["roster_sha256"] or digest(state/"ENVIRONMENT.json") != a["environment_sha256"]:
        raise ValueError("Run bindings changed")


def work(state, key):
    runtime.below_normal()
    job = state/"jobs"/key
    runtime.child_handshake(job, "worker")
    a = read(state/"ACCEPTANCE.json")
    binding = read(job/"STARTED.json")
    if binding["acceptance_sha256"] != digest(state/"ACCEPTANCE.json"):
        raise ValueError("Changed acceptance")
    verify(state, a)
    plan = next(p for p in read(state/"ROSTER.json") if p["id"] == key)
    cell = plan["cell"]
    output = Path(a["external"])/key
    output.mkdir()
    family = cell["family"]
    parent_hashes = {}
    if family == "XC":
        parent = identity(dict(cell, family="XA"))
        terminal = read(state/"jobs"/parent/"COMPLETE.json")
        parent_result = state/"jobs"/parent/"RESULT.json"
        if terminal["state"] != "VERIFIED" or terminal["result_sha256"] != digest(parent_result):
            raise ValueError("XA source world is unverified")
        parent_hashes = read(parent_result)["points"]
    observed, rebuilt, hashes = [], [], {}
    for w in range(WORLDS):
        records = {}
        for phase in ("original", "replay"):
            filename = f"{w:02d}-{phase}.npz"
            if family == "XC":
                path = Path(a["external"])/parent/filename
                if digest(path) != parent_hashes[filename]:
                    raise ValueError("XA source points changed")
                with np.load(path, allow_pickle=False) as data:
                    points = question_points(cell, w, "study", data)
            else:
                points = fitted_points(cell, w, "study")
            hashes[filename] = save_world(output/filename, points)
            records[phase] = hashes[filename]
            if phase == "original":
                observed.append(scores(family, points))
                with np.load(output/filename, allow_pickle=False) as data:
                    rebuilt.append(scores(family, data, True))
        if records["original"] != records["replay"]:
            raise ArithmeticError(f"Full replay differs at world {w}")
        compare(dict((k,list(v)) for k,v in observed[-1].items()),
                dict((k,list(v)) for k,v in rebuilt[-1].items()))
        write(job/"PROGRESS.json", dict(worlds=w+1, cpu=time.process_time(), at=now().isoformat()), immutable=False)
    summary = summarize(observed)
    reference = summarize(rebuilt, True)
    compare(summary, reference)
    write(job/"RESULT.json", dict(cell=cell, summary=summary, reconstruction=reference,
                                  world_scores=observed, points=hashes, acceptance_sha256=binding["acceptance_sha256"]))


def dispatch(state, p, a):
    key = p["id"]
    job = state/"jobs"/key
    job.mkdir(parents=True, exist_ok=True)
    write(job/"STARTED.json", dict(at=now().isoformat(), acceptance_sha256=digest(state/"ACCEPTANCE.json")))
    log = (job/"worker.log").open("xb")
    child = subprocess.Popen([sys.executable,"-B","-m","runners.run_v32","worker",str(state),key],
                             cwd=REPO, env=env_for(REPO), stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    try:
        handle = runtime.attach_child(child, job, "worker")
    finally:
        log.close()
    return dict(plan=p, child=child, handle=handle, job=job)


def finish(item, reason=None):
    h = ctypes.c_void_p(item["handle"])
    child = item["child"]
    if reason and child.poll() is None:
        ctypes.windll.kernel32.TerminateProcess(h, 1)
    child.wait(timeout=15)
    used = runtime.child_cpu(item["handle"])
    ctypes.windll.kernel32.CloseHandle(h)
    job = item["job"]
    result = job/"RESULT.json"
    ok = not reason and child.returncode == 0 and result.is_file()
    terminal = dict(state="VERIFIED" if ok else "FAILED", cpu_seconds=used, at=now().isoformat(),
                    result_sha256=digest(result) if ok else None, reason=reason or (None if ok else "See worker.log"))
    write(job/"COMPLETE.json", terminal)
    return terminal


def run(state):
    runtime.below_normal()
    a = read(state/"ACCEPTANCE.json")
    verify(state, a)
    if runtime.environment() != read(state/"ENVIRONMENT.json"):
        raise ValueError("Scientific environment changed")
    plans = read(state/"ROSTER.json")
    active, done, failed = {}, {}, {}
    samples, previous, slots = [], None, 4
    opened = now()
    with owner(state/"controller"):
        if (state/"QUEUE_COMPLETE.json").exists():
            raise ValueError("V32 is already terminal")
        for p in plans:
            job = state/"jobs"/p["id"]
            if (job/"STARTED.json").exists():
                if not (job/"COMPLETE.json").exists():
                    raise ValueError("Interrupted job needs ownership reconciliation")
                done[p["id"]] = read(job/"COMPLETE.json")
                if done[p["id"]]["state"] == "FAILED":
                    failed[p["cell"]["family"]] = p["id"]
        projected = sum(p["projected_cpu_seconds"]+3 for p in plans if p["id"] not in done)
        eta = opened + timedelta(seconds=projected/4*1.3 + 60)
        write(state/"WAKE_PLAN.json", dict(opened=opened.isoformat(), expected_end=eta.isoformat(),
              fallback=(opened+timedelta(hours=6)).isoformat(), signal="controller exit / QUEUE_COMPLETE.json",
              routine_checks=1, interactive_delivery="active completion wait"), immutable=False)
        try:
            for family in ("XA","XB","XC"):
                queue = [p for p in plans if p["cell"]["family"]==family and p["id"] not in done]
                if family in failed or (family == "XC" and "XA" in failed):
                    continue
                while queue or active:
                    load, previous = host_sample(previous)
                    if load is not None:
                        stamp = time.monotonic()
                        samples.append((stamp,load))
                        samples = [(s,v) for s,v in samples if s >= stamp-620]
                        slots = load_limit(samples, slots)
                    for key, item in list(active.items()):
                        reason = None
                        if runtime.child_cpu(item["handle"]) >= item["plan"]["reservation"]:
                            reason = "CPU reservation exhausted"
                        elif runtime.memory()["available"] < 2*GIB:
                            reason = "Host memory floor"
                        if reason or item["child"].poll() is not None:
                            done[key] = finish(item, reason)
                            del active[key]
                            if done[key]["state"] == "FAILED":
                                failed[family] = key
                                queue.clear()
                    used = a["initial_cpu"]+time.process_time()+sum(r["cpu_seconds"] for r in done.values())
                    reserved = sum(i["plan"]["reservation"] for i in active.values())
                    while queue and len(active) < slots and family not in failed:
                        p = queue[0]
                        if p["reservation"] + reserved + used + 120 > LIMIT:
                            if not active:
                                failed[family] = "budget hold"
                                queue.clear()
                            break
                        if shutil.disk_usage(state).free < a["local_floor_bytes"] or shutil.disk_usage(a["external"]).free < a["external_floor_bytes"]+a["storage_allowance_bytes"]:
                            failed[family] = "storage hold"
                            queue.clear()
                            break
                        active[p["id"]] = dispatch(state, p, a)
                        reserved += p["reservation"]
                        queue.pop(0)
                    write(state/"STATUS.json",dict(at=now().isoformat(),pid=os.getpid(),family=family,
                          slots=slots,active=list(active),done=len(done),cpu=used,held=failed),immutable=False)
                    if active:
                        time.sleep(2)
        finally:
            for key, item in active.items():
                done[key] = finish(item, "controller exit")
        total = a["initial_cpu"]+time.process_time()+sum(r["cpu_seconds"] for r in done.values())
        write(state/"QUEUE_COMPLETE.json",dict(at=now().isoformat(),cells=done,holds=failed,cpu_seconds=total,
              unrun=[p["id"] for p in plans if p["id"] not in done]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare","queue","worker"))
    parser.add_argument("state", type=Path)
    parser.add_argument("key", nargs="?")
    args = parser.parse_args()
    state = args.state.resolve()
    if args.mode == "prepare":
        prepare(state)
    elif args.mode == "queue":
        run(state)
    else:
        try:
            work(state, args.key)
        except Exception:
            write(state/"jobs"/args.key/"FAILURE.json", dict(traceback=traceback.format_exc(),cpu=time.process_time()))
            raise


if __name__ == "__main__":
    main()
