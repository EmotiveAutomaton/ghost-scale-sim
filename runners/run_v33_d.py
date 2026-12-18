"""Finite, ordered dispatch for Family D. Scientific output is append-only."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

ROOT = Path("../.local/v33/D")
LIMIT = 24 * 3600
# Covers imports of the calibration pool, checking, controller and report work.
OVERHEAD = 450
TAIL = 2  # additional process teardown allowance per diary


def read(path):
    return json.loads(path.read_bytes())


def record(name, body):
    with (ROOT / name).open("x", encoding="utf-8") as stream:
        json.dump(body, stream, allow_nan=False, indent=2)


def done():
    return {int(p.stem): read(p) for p in ROOT.glob("[0-9][0-9][0-9].json")}


def charge(rows):
    return OVERHEAD + read(ROOT / "controls.json")["cpu_seconds"] + sum(
        v["cpu_seconds"] + TAIL for v in rows.values())


def forecast(first):
    # The number of within-person pairs grows quadratically with diary length.
    a, b = (first["fit_seconds"][k] for k in ("all", "clean"))
    unit = first["cpu_seconds"] - a - b + TAIL
    full = 240 * a + 120 * b + 10 * (4 + 16) * (a + b) + 260 * unit + OVERHEAD + 60
    return dict(all=a, clean=b, per_diary_other=unit, full_seconds=full, ceiling=LIMIT)


def roster(estimate):
    cost = estimate["full_seconds"]
    counts = [20] * 12 + [10, 10]
    for i in reversed(range(12)):
        if cost <= LIMIT:
            break
        counts[i] = 10
        cost -= 10 * (estimate["all"] + estimate["per_diary_other"])
    for i in reversed(range(14)):
        if cost <= LIMIT:
            break
        counts[i] = 0
        cost -= 10 * ((estimate["all"] + estimate["clean"]) * {12: 4, 13: 16}.get(i, 1)
                      + estimate["per_diary_other"])
    return counts


def dispatch(stage):
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    rows = done()
    if 0 not in rows:
        raise RuntimeError("First timed diary required")
    if stage == "first":
        estimate = forecast(rows[0])
        record("plan.json", dict(forecast=estimate, counts=roster(estimate)))
        print("First timed diary projection", estimate, flush=True)
    plan = read(ROOT / "plan.json")
    jobs = [20 * i + j for i, count in enumerate(plan["counts"]) for j in range(count)]
    if stage != "first" and not (ROOT / "first.checked").exists():
        raise RuntimeError("Check the first three cells before proceeding")
    if stage == "dense" and not (ROOT / "standard.checked").exists():
        raise RuntimeError("Check standard densities before D7")
    bounds = {"first": (0, 60), "standard": (60, 240), "dense": (240, 280)}[stage]
    pending = [j for j in jobs if bounds[0] <= j < bounds[1] and j not in rows]
    if {int(p.stem) for p in ROOT.glob("*.start")} != rows.keys():
        raise RuntimeError("Unresolved worker. Inspect its receipt before continuing.")
    available = min(os.process_cpu_count(), len(psutil.Process().cpu_affinity()))
    # Estimate the capacity left by unrelated work. Update at admission only.
    # A busy host delays new work and never interrupts a started diary.
    slots = max(1, math.ceil(available * (1 - psutil.cpu_percent(interval=3) / 100)))
    initial = slots
    observed = time.monotonic()
    initial_cpu = sum(v["cpu_seconds"] for v in rows.values())
    capacity = [slots]
    flags = (subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name == "nt" else 0
    running = {}
    failed = []
    while pending or running:
        for j, (process, cap) in list(running.items()):
            status = process.poll()
            if status is None:
                continue
            del running[j]
            if status:
                failed.append(j)
                continue
            rows[j] = read(ROOT / f"{j:03}.json")
            assert rows[j]["cpu_seconds"] < cap
            if len(rows) % 10 == 0:
                print("Sealed", len(rows), "charged", round(charge(rows), 1), flush=True)
        if pending and time.monotonic() - observed >= 60:
            current = sum(v["cpu_seconds"] for v in rows.values())
            for j in running:
                meter = ROOT / f"{j:03}.meter"
                if meter.exists():
                    fields = meter.read_text().split()
                    current += float(fields[0]) if fields else 0
            own = (current - initial_cpu) / (time.monotonic() - observed)
            idle = available * (1 - psutil.cpu_percent(interval=None) / 100)
            slots = min(available, max(1, math.ceil(own + idle)))
            capacity.append(slots)
            observed, initial_cpu = time.monotonic(), current
        if failed:
            if not running:
                raise RuntimeError(f"Failed diary workers {failed}")
        else:
            while pending and len(running) < slots:
                j = pending[0]
                reserved = sum(cap + TAIL for _, cap in running.values())
                free = math.floor(LIMIT - charge(rows) - reserved - TAIL)
                # Allow more than four and sixteen times the observed mean
                # two-cut cost. Leave an extra draw-block buffer for D7.
                want = 900 if j < 240 else (1400 if j < 260 else 4400)
                buffer = 0 if j < 240 else (40 if j < 260 else 150)
                if free < want and running:
                    break
                if free < want:
                    raise RuntimeError("Insufficient reservation. Review remaining allowance.")
                if shutil.disk_usage(ROOT).free < 5 * 2**30 + 64 * 2**20:
                    raise RuntimeError("Metadata floor")
                if psutil.virtual_memory().available < 6 * 2**30:
                    break
                pending.pop(0)
                with (ROOT / f"{j:03}.log").open("xb") as log:
                    process = subprocess.Popen(
                        [sys.executable, "-B", "-u", "-m", "runners.fit_v33_d", str(j), str(want - buffer)],
                        creationflags=flags, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                running[j] = process, want
        if pending or running:
            time.sleep(1)
    record(stage + ".closed", dict(count=len(rows), charged=charge(rows), controller=time.process_time(),
                                    slots=initial, capacity=capacity, completed=sorted(rows)))
    print(stage, "closed", len(rows), charge(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["first", "standard", "dense"])
    dispatch(parser.parse_args().stage)
