"""This is a demonstration in a made world, not evidence about people."""
import argparse
import os
import shutil
import time

import numpy as np
import psutil
import threadpoolctl

from runners import continue_v37 as m, run_v37 as q, repair_v37_g as earlier
from runners.resume_v37 import stable
from ghostscale.validation.soundingline.v38 import runtime as rt
from ghostscale.validation.soundingline.v37 import control_repairs as repair, follow as p, follow_scores as scores
from ghostscale.validation.soundingline.v37.base import (
    ROOT, DOC, OUT, HOME, CAVEAT, KEYS, PACKET, archive, require, sha, digest, read, utc)

WORK = HOME/"control-repairs"
PLAN = OUT/"plans/CONTROL_REPAIRS.json"
RESULTS = OUT/"control-repairs"
PARENTS = {"H48": "H", "D3": "D"}
UNITS = ("H", "D", "H48", "D3")


def capacity():
    # The foreground job can use only the vacant slot alongside G100.
    m.capacity()
    owner = rt.shared(HOME/"STATUS.json")
    waiter = rt.shared(rt.HOME/"STATUS.json")
    active = set(owner.get("active", {}))
    ctrl = read(HOME/"control.json")
    require(not (WORK/"STOP").exists() and not owner.get("ready") and not owner.get("readers") and
            active <= {"G100"} and len(active) < min(2, ctrl["workers"]) and
            ctrl["threads"] == 1 and not ctrl["gpu"] and owner["registration"] == rt.PREVIOUS and
            waiter["state"] == "queued" and not waiter.get("active"), "no vacant V37 slot")
    require(owner["states"]["Erepair"] == "INSTRUMENT FAILED" and
            all(owner["states"][k] == "diagnose" for k in ("H","D")), "predecessor disposition")


def register():
    spec, parent = m.binding()
    used = earlier.previous_keys()
    for path in [earlier.LOCAL]+[m.LOCAL/k for k in p.UNITS]:
        ledger = read(path/"keys.json")
        expected = read(path/"spec.json")["keys"] if path == earlier.LOCAL else spec["plans"][path.name]["keys"]
        require(q.seal(ledger) == expected and used.isdisjoint(map(int, ledger)), "streams")
        used.update(map(int, ledger))
    require(len(used) == spec["total"], "parent ledger")
    extra = [PLAN.parent/name for name in ("G_FLOOR.json", "A2_REPAIR.json", "A3_ALIGNMENT.json")]
    for path in extra:
        prior = read(path)
        old_id = prior.pop("identity")
        q.check(prior, old_id, ROOT)
        require(prior["prior"] == len(used) and used.isdisjoint(map(int, prior["keys"])), "earlier keys")
        used.update(map(int, prior["keys"]))
    before = len(used)
    pins = spec["pins"].copy()
    files = [*extra, m.PLAN, DOC/"CONTROL_REPAIRS.md", ROOT/q.SCI/"control_repairs.py",
             ROOT/"runners/repair_v37_controls.py", ROOT/"tests/test_v37_control_repairs.py",
             ROOT/"runners/resume_v37.py", m.file("B"), OUT/"B_FOLLOW_AUDIT.json",
             ROOT/q.SCI.parent/"v38/runtime.py", ROOT/q.SCI.parent/"v38/design.py",
             OUT/"Erepair_FOLLOW_AUDIT.json"]
    plans = {}
    for unit in UNITS:
        if unit in PARENTS:
            require(not m.file(unit).exists() and not (m.LOCAL/unit/"STATUS.json").exists(), "already started")
            plans[unit] = spec["plans"][unit]
            continue
        audit = OUT/(unit+"_FOLLOW_AUDIT.json")
        original = read(m.file(unit))
        require(read(audit)["registration"] == parent and
                read(audit)["stages"]["primary"]["sha"] == sha(m.file(unit)) and
                original["state"] == "diagnose" and not original["outcome"]["gate"], "repair authority")
        files.extend([audit, m.file(unit), DOC/(unit+"_DIAGNOSIS.md")])
        stages, keys = p.allocate(unit, used)
        plans[unit] = dict(stages=stages, keys=q.seal(keys))
        m.fixed(WORK/unit/"keys.json", keys)
    for f in files:
        pins[f.relative_to(ROOT).as_posix()] = sha(f)
    plan = dict(caveat=CAVEAT, parent=parent, packet=PACKET, registered=utc(), pins=pins,
                plans=plans, prior=before, total=len(used))
    token = q.seal(plan)
    for rel, checksum in pins.items():
        dest = HOME/"capsules"/token/rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/rel, dest)
        require(sha(dest) == checksum, "snapshot")
    m.fixed(PLAN, dict(plan, identity=token))
    print("registered", token, before, len(used), flush=True)


def output(unit, stage="primary"):
    return RESULTS/unit/(stage+".json")


def proof(unit):
    return output(unit, "audit")


def binding():
    plan = read(PLAN)
    token = plan.pop("identity")
    require(m.binding()[1] == plan["parent"], "parent")
    for root in (ROOT, HOME/"capsules"/token):
        q.check(plan, token, root)
    return plan, token


def admission(unit, token):
    if unit not in PARENTS:
        return sha(OUT/(unit+"_FOLLOW_AUDIT.json")), {}
    parent = PARENTS[unit]
    evidence = read(proof(parent))
    require(evidence["registration"] == token and evidence["unit"] == parent and
            evidence["state"] == read(output(parent))["state"] == "verified" and
            all(sha(output(parent, s)) == evidence["stages"][s]["sha"] for s in p.stages(parent)),
            "unqualified repair")
    require(not (m.LOCAL/unit/"STATUS.json").exists() and not m.file(unit).exists(), "original already started")
    locks = {k: read(output(parent, k))["outcome"] for k in ("cut", "pilot")} if unit == "D3" else {}
    return sha(proof(parent)), locks


def batch(path, unit, stage, i, c, lo, hi, keys, locks, identity):
    start, tick = time.process_time(), time.perf_counter()
    proc = psutil.Process()
    path.mkdir(parents=True)
    stable(path/"identity.json", dict(id=identity, cell=i, start=lo, stop=hi, unit=unit, stage=stage,
                                     pid=proc.pid, created=proc.create_time(), started=utc()))
    try:
        for side in ("original", "replay"):
            data = []
            for r in range(lo, hi):
                require(not any((base/"STOP").exists() for base in (WORK, HOME, m.LOCAL)), "stop")
                KEYS.clear()
                value = repair.run(unit, stage, c, r, locks)
                require(KEYS == p.index(p.addresses(unit, stage, c, r)) and
                        all(keys[str(k)] == digest(raw) for k, raw in KEYS.items()), "coverage")
                data.append(dict(cell=i, rep=r, id=identity, result=value))
            q.freeze(path/(side+".z"), data)
        checksum = sha(path/"original.z")
        require(checksum == sha(path/"replay.z"), "replay")
        pools = threadpoolctl.threadpool_info()
        require(pools and all(row["num_threads"] == 1 for row in pools) and os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
                and (os.name != "nt" or proc.nice() == psutil.BELOW_NORMAL_PRIORITY_CLASS), "resources")
        stable(path/"complete.json", dict(id=identity, cell=i, start=lo, stop=hi, original=checksum,
                                          threads=1, device=False, cpu=time.process_time()-start,
                                          elapsed=time.perf_counter()-tick, ended=utc()))
    except BaseException as err:
        stable(path/"failed.json", dict(error=str(err), cpu=time.process_time()-start, ended=utc()))
        raise


def stage_run(unit, stage, spec, token, keys, locks, prior, review):
    begin = time.process_time()
    roster = spec["plans"][unit]["stages"][stage]
    folder = WORK/unit
    header = dict(parent=token, unit=unit, stage=stage, prior=prior, cells=q.seal(roster), locks=q.seal(locks))
    identity = q.seal(header)
    dest = output(unit, stage)
    admission_file = folder/stage/"admission.json"
    if not review:
        m.fixed(admission_file, dict(header, id=identity))
    require(read(admission_file) == dict(header, id=identity), "admission")
    archive_root = archive()/"control-repairs"/unit/stage/identity
    proc = psutil.Process()
    total = sum(n for c, n in roster)
    cpu = elapsed = fresh = 0.
    count = 0
    tables, receipts = [], []
    for i, (cell, n) in enumerate(roster):
        raw = []
        for lo, hi in m.batches(unit, stage, i, n):
            if lo == 0 or unit == "D3":
                capacity()
            base = archive_root/f"{i:05d}-{lo:03d}"
            found = list(base.glob("*/complete.json"))
            require(len(found) <= 1 and not list(base.glob("*/failed.json")), "attempt history")
            if not found:
                require(not review and not dest.exists(), "missing archive")
                path = base/f"try-{len(list(base.glob('try-*'))):03d}"
                batch(path, unit, stage, i, cell, lo, hi, keys, locks, identity)
                fresh += read(path/"complete.json")["cpu"]
            else:
                path = found[0].parent
            receipt, chunk = q.resolve(path, identity, i, lo, hi)
            meta = read(path/"identity.json")
            require(meta["unit"] == unit and meta["stage"] == stage and
                    all(meta[k] == receipt[k] for k in ("start", "stop", "cell", "id")), "ownership")
            receipts.append(dict(key=path.relative_to(archive_root).as_posix(), sha=sha(path/"complete.json")))
            raw.extend(row["result"] for row in chunk)
            cpu += receipt["cpu"]
            elapsed += receipt["elapsed"]
            count += len(chunk)
            if len(receipts) == 1:
                first = dict(count=len(chunk), elapsed=receipt["elapsed"], projected=receipt["elapsed"]*total/len(chunk))
            if not review:
                stable(folder/"STATUS.json", dict(header, id=identity, pid=proc.pid, created=proc.create_time(),
                                                  complete=count, total=total, cpu=cpu, elapsed=elapsed,
                                                  state="running", heartbeat=utc(), first=first))
        KEYS.clear()
        summary = repair.summarize(unit, stage, cell, raw, locks)
        require(all(keys[str(k)] == digest(v) for k, v in KEYS.items()), "summary addresses")
        tables.append((cell, summary))
    KEYS.clear()
    value = scores.outcome(unit, stage, tables)
    require(all(keys[str(k)] == digest(v) for k, v in KEYS.items()), "comparison addresses")
    if unit == "H" and stage == "pilot":
        value["labels"], = [v for c, v in tables if c["world"] == "labels"]
    if unit == "D" and stage == "primary" and value["gate"]:
        source = read(m.file("B"))
        require(source["state"] == "verified" and sha(m.file("B")) == read(OUT/"B_FOLLOW_AUDIT.json")[
            "stages"]["primary"]["sha"], "B binding")
        value["holm"] = scores.comparisons.holm(read(OUT/"A1_PRIMARY.json")["outcome"], value, source["outcome"])
    state = "verified" if stage != "primary" or value.get("gate", True) else "INSTRUMENT FAILED"
    require(count == total, "grid")
    data = dict(header, id=identity, packet=PACKET, caveat=CAVEAT, complete=count, cells_count=len(roster),
                first=first, worker_cpu=cpu, elapsed=elapsed, receipts=receipts, state=state, outcome=value)
    if not review and not dest.exists():
        q.check(spec, token, ROOT)
        m.fixed(dest, dict(data, overhead_cpu=max(0., time.process_time()-begin-fresh), finished=utc()))
    saved = read(dest)
    require(all(q.seal(saved[k]) == q.seal(v) for k, v in data.items()), "reconstruction")
    stamp = dict(id=identity, sha=sha(dest))
    settlement = folder/stage/"settled.json"
    if not review:
        m.fixed(settlement, stamp)
        stable(folder/"STATUS.json", dict(header, **stamp, state=state, complete=total, cpu=cpu,
                                          total=total, elapsed=elapsed, first=first, heartbeat=utc()))
    require(read(settlement) == stamp, "settlement")
    print(unit, stage, count, state, "audit" if review else "worker", flush=True)
    return saved, dict(sha=stamp["sha"], count=count, state=state, chunks=len(receipts), cpu=cpu,
                       overhead_cpu=saved["overhead_cpu"], verify_cpu=time.process_time()-begin)


def inspect_unit(unit, review):
    spec, token = binding()
    prior, locks = admission(unit, token)
    keys = read((m.LOCAL if unit in PARENTS else WORK)/unit/"keys.json")
    require(q.seal(keys) == spec["plans"][unit]["keys"], "key binding")
    require(not proof(unit).exists(), "already audited")
    stages = {}
    for stage in p.stages(unit):
        saved, stages[stage] = stage_run(unit, stage, spec, token, keys, locks, prior, review)
        prior = stages[stage]["sha"]
        if unit == "D" and stage in ("cut", "pilot"):
            locks[stage] = saved["outcome"]
    if review:
        q.check(spec, token, ROOT)
        m.fixed(proof(unit), dict(caveat=CAVEAT, packet=PACKET, registration=token, unit=unit, stages=stages,
                                  state=saved["state"], checked=utc(), verifier=sha(__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("unit", choices=("register", *UNITS))
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    with q.exclusive(HOME/"inspection.lock"), q.exclusive(WORK/"study.lock"):
        capacity()
        if args.unit == "register":
            require(not PLAN.exists() and not args.audit, "duplicate")
            register()
        else:
            inspect_unit(args.unit, args.audit)
