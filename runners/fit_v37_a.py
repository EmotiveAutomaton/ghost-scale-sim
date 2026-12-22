"""This is a demonstration in a made world, not evidence about people."""
import argparse
import collections
import functools
from pathlib import Path
import os
import shutil
import time
import zlib

from runners import run_v37 as q
import psutil
import threadpoolctl
from runners.register_v37_c2 import checked_seeds
from ghostscale.validation.soundingline.v37 import a
from ghostscale.validation.soundingline.v37.base import (
    CAVEAT, DOC, FLOOR, HOME, KEYS, OUT, PACKET, ROOT, archive, authorize, digest,
    encode, read, require, save, sha, utc)

LOCAL = HOME / "A1-r1"
STAGES = ("pilot", "screen", "primary")
SOURCE = Path("ghostscale/validation/soundingline")
PROCESS = psutil.Process()


def sources():
    files = set(q.pins("A"))
    files.update([str(p.relative_to(ROOT).as_posix()) for p in
                  (DOC/"A1_PLAN.md", OUT/"plans/A1.json", OUT/"A0.json", OUT/"EXACT.json", OUT/"C2_STREAMS.json")])
    files.update(["runners/fit_v37_a.py", "runners/register_v37_c2.py", "tests/test_v37_a.py"])
    files.update((SOURCE/"v36"/(m+".py")).as_posix()
                 for m in ("__init__", "codec", "world", "common", "protocol"))
    return {path: sha(ROOT/path) for path in sorted(files)}


def keys_for(namespace):
    entries = {}
    for address in a.all_addresses(namespace):
        raw = encode(["V37", *address])
        k = zlib.crc32(raw)
        if k in entries:
            return None
        entries[k] = digest(raw)
    return entries


def register():
    require(read(OUT/"EXACT.json")["result"]["checks"]["A0"]["replay"] and
            read(OUT/"A0.json")["result"]["pass_check"], "A0")
    for name in ("C1", "G1", "E"):
        state = read(HOME/"waves"/name/"STATUS.json")
        require(state["complete"] > 0 and state["id"] == read(OUT/"plans"/(name+".json"))["identity"],
                "reference admission")
    seen = checked_seeds()
    p = HOME / "waves/C2"
    extra = read(p/"keys.json")
    require(q.seal(extra) == read(p/"spec.json")["keys"] and not seen.keys() & set(map(int,extra)),
            "C2 seeds")
    seen.update(dict.fromkeys(map(int,extra), "C2"))
    require(len(seen) == read(OUT/"C2_STREAMS.json")["checked"], "calibration seed coverage")
    failed = HOME / "A1"
    old = read(failed/"spec.json")
    previous = read(failed/"seal.json")["id"]
    require(read(OUT/"plans/A1.json")==dict(old, identity=previous) and
            q.seal(old)==previous and q.status(failed)["complete"]==0 and
            q.status(failed)["state"]=="fault", "preflight history")
    q.check(old, previous, HOME/"capsules"/previous)
    path = archive()/"A1"/previous/"pilot"
    failure, = path.glob("*/*/failure.json")
    require(not list(path.glob("*/*/*.z")) and not list(path.glob("*/*/complete.json"))
            and "expected 7, got 6" in read(failure)["error"], "unexpected initial fit")
    old_keys = read(failed/"keys.json")
    require(q.seal(old_keys)==old["keys"], "previous seal")
    seen.update(dict.fromkeys(map(int,old_keys), "unused"))
    namespace = 1
    while True:
        keys = keys_for(namespace)
        if keys and not keys.keys() & seen.keys():
            break
        namespace += 1
    keys = {str(k):v for k,v in keys.items()}
    fault = dict(prior=previous, evidence=sha(failure), cpu=read(failure)["cpu"], completed=0,
                 reason="Pilot development-world count omitted. Detected before drawing any tape.",
                 correction="Use 40 development worlds as specified in V36. Reserve all earlier keys.")
    spec = dict(caveat=CAVEAT, preflight=fault, packet=PACKET, pins=sources(), registered=utc(),
                stages={s:dict(schedule=a.SCHEDULE[s], cases=list(a.cases(s))) for s in STAGES},
                prior=len(seen), namespace=namespace, key_count=len(keys), keys=q.seal(keys))
    token = q.seal(spec)
    require(not (LOCAL/"seal.json").exists() and not (OUT/"plans/A1_r1.json").exists(), "registered")
    cap = HOME/"capsules"/token
    for key, value in spec["pins"].items():
        dest = cap / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/key, dest)
        require(sha(dest)==value, "source capsule")
    save(LOCAL/"keys.json", keys)
    save(LOCAL/"spec.json", spec)
    save(OUT/"plans/A1_r1.json", dict(spec,identity=token))
    save(LOCAL/"seal.json", dict(id=token))
    print("A1", token, len(keys), "distinct new keys on namespace", namespace, flush=True)


def binding():
    spec = read(LOCAL/"spec.json")
    token = read(LOCAL/"seal.json")["id"]
    q.check(spec, token, ROOT)
    q.check(spec, token, HOME/"capsules"/token)
    require(dict(spec,identity=token)==read(OUT/"plans/A1_r1.json"), "registration")
    keys = read(LOCAL/"keys.json")
    require(q.seal(keys)==spec["keys"] and
            keys=={str(k):v for k,v in keys_for(spec["namespace"]).items()}, "seeds")
    return spec, token, keys


@functools.lru_cache(maxsize=1)
def physical_cores():
    return psutil.cpu_count(logical=False)


def free_capacity(interval=1.):
    """Allow an extra scientist only with a measured spare physical core."""
    cores = physical_cores()
    require(cores is not None, "core count")
    start = time.perf_counter()
    before = psutil.cpu_times()
    time.sleep(interval)
    after = psutil.cpu_times()
    elapsed = time.perf_counter()-start
    used = (after.user-before.user+after.system-before.system)/elapsed
    return dict(physical=cores, used=used, free=cores-used, at=utc())


def permit(state):
    while True:
        authorize()
        require(not (LOCAL/"STOP").exists() and read(HOME/"control.json")["workers"]<=3, "slots")
        live = q.status(HOME).get("active", {})
        measurement = free_capacity()
        state.update(capacity=measurement, heartbeat=utc())
        if len(live) < 2 or measurement["free"] >= 1:
            state["state"] = "running"
            save(LOCAL/"STATUS.json",state)
            return
        state["state"] = "awaiting free core"
        save(LOCAL/"STATUS.json",state)
        time.sleep(12)


def label(cell):
    return "-".join(map(str, cell))


def check_streams(keys, stage, namespace, cell, rep):
    expected = {zlib.crc32(encode(["V37", *x])):encode(["V37", *x])
                for x in [*a.addresses(stage, namespace, cell[2], rep), *a.held_keys(stage,namespace)]}
    require(KEYS == expected and all(keys.get(str(k)) == digest(v) for k,v in KEYS.items()),
            "unregistered random tape")


def process_one(folder, token, spec, keys, stage, cell, rep, selection):
    ns = spec["namespace"]
    job = dict(id=token, stage=stage, cell=list(cell), rep=rep, selection=q.seal(selection))
    job_id = q.seal(job)
    path = folder / (label(cell)+"-"+str(rep).zfill(2))
    completed = list(path.glob("try-*/complete.json"))
    require(len(completed) <= 1, "duplicate receipt")
    if not completed:
        attempt = path / ("try-%03d"%len(list(path.glob("try-*"))))
        attempt.mkdir(parents=True)
        cpu, wall = time.process_time(), time.perf_counter()
        save(attempt/"identity.json", dict(job=job,identity=job_id,started=utc(),
                                          pid=os.getpid(),created=PROCESS.create_time()))
        try:
            for side in ("original", "replay"):
                KEYS.clear()
                row = a.fit(stage, ns, cell, rep, selection)
                check_streams(keys, stage, ns, cell, rep)
                q.freeze(attempt/(side+".z"), dict(identity=job_id, result=row))
            h = sha(attempt/"original.z")
            require(h == sha(attempt/"replay.z"), "refit disagreement")
            payload = q.unpack(attempt/"original.z")
            require(payload["identity"] == job_id, "payload binding")
            values = a.verify(stage, ns, cell, rep, selection, payload["result"])
            require(all(t["num_threads"]==1 for t in threadpoolctl.threadpool_info()) and
                    os.environ["CUDA_VISIBLE_DEVICES"]=="-1", "CPU contract")
            if os.name=="nt":
                require(PROCESS.nice()==psutil.BELOW_NORMAL_PRIORITY_CLASS, "priority")
            save(attempt/"complete.json", dict(identity=job_id, original=h, means=q.seal(values),
                 ended=utc(), cpu=time.process_time()-cpu, elapsed=time.perf_counter()-wall,
                 threads=1, device=False))
        except BaseException as exc:
            save(attempt/"failure.json", dict(cpu=time.process_time()-cpu,error=str(exc),ended=utc()))
            raise
    else:
        attempt = completed[0].parent
        raw = q.unpack(attempt/"original.z")
        require(raw["identity"]==job_id, "resume binding")
        KEYS.clear()
        values = a.verify(stage, ns, cell, rep, selection, raw["result"])
    receipt = read(attempt/"complete.json")
    ident = read(attempt/"identity.json")
    require(ident["job"]==job and ident["identity"]==receipt["identity"]==job_id and
            receipt["means"]==q.seal(values) and receipt["threads"]==1 and not receipt["device"] and
            receipt["original"]==sha(attempt/"original.z")==sha(attempt/"replay.z"), "evidence")
    return values, dict(identity=job_id,location=attempt.relative_to(folder).as_posix(),
                        sha=sha(attempt/"complete.json"),cpu=receipt["cpu"],elapsed=receipt["elapsed"])


def one_stage(stage, spec, token, keys, selection, prior):
    cases = list(a.cases(stage))
    fits = a.SCHEDULE[stage][0]
    folder = archive()/"A1"/token/stage
    locked = dict(stage=stage, id=token, selection=selection, prior=prior,
                  cases=spec["stages"][stage]["cases"], fits=fits)
    pin = LOCAL/stage/"admission.json"
    if not pin.exists():
        save(pin, dict(locked,at=utc()))
    require(all(read(pin)[k]==v for k,v in locked.items()), "stage lock")
    final = OUT/("A1_"+stage.upper()+".json")
    checkpoint = LOCAL/stage/"settled.json"
    if checkpoint.exists():
        require(final.exists() and read(checkpoint)==dict(id=token,sha=sha(final),admission=sha(pin)),
                "prior settlement")
        return read(final)
    start_cpu = time.process_time()
    state = dict(stage=stage,id=token,started=utc(),pid=os.getpid(),created=PROCESS.create_time(),
                 total=fits*len(cases),complete=0,cpu=0.,elapsed=0.,admission=sha(pin))
    permit(state)
    last_check = time.monotonic()
    receipts, costs = [], collections.defaultdict(list)
    for rep in range(fits):
        for cell in cases:
            if time.monotonic()-last_check>30:
                permit(state)
                last_check = time.monotonic()
            require(not (HOME/"STOP").exists() and not (LOCAL/"STOP").exists(), "operator stop")
            require(min(shutil.disk_usage(archive()).free,shutil.disk_usage(LOCAL).free)>FLOOR+2**30,
                    "storage")
            values, proof = process_one(folder,token,spec,keys,stage,cell,rep,selection)
            costs[label(cell)].append(values)
            receipts.append(proof)
            state.update(complete=len(receipts), cpu=state["cpu"]+proof["cpu"],
                         elapsed=state["elapsed"]+proof["elapsed"], heartbeat=utc(), last=proof)
            if len(receipts)==1:
                state.update(first=proof, projected_hours=proof["elapsed"]*state["total"]/3600.)
                print(stage,"first verified pair",proof,"projection",state["projected_hours"],
                      "worker hours at first-pair cost",flush=True)
                save(LOCAL/stage/"timing.json",dict(first=proof,projected_hours=state["projected_hours"]))
            save(LOCAL/"STATUS.json",state)
    require(len({r["identity"] for r in receipts})==state["total"], "stage coverage")
    require(all(sha(folder/p["location"]/"complete.json")==p["sha"] for p in receipts), "receipt drift")
    q.check(spec, token, ROOT)
    if stage == "pilot":
        scores = {label(c[:2]):costs[label(c)] for c in cases}
        outcome = a.qualify(scores)
    else:
        outcome = a.sweep(stage, spec["namespace"], selection, costs)
    result = dict(caveat=CAVEAT,packet=PACKET,registration=token,admission=sha(pin),
                  prior=prior,stage=stage,pairs=len(receipts),costs=dict(costs),proofs=receipts,
                  outcome=outcome,cpu=state["cpu"],elapsed=state["elapsed"],
                  invocation_cpu=time.process_time()-start_cpu,finished=utc())
    if final.exists():
        actual = read(final)
        require(all(q.seal(v)==q.seal(actual[k]) for k,v in result.items()
                    if k not in ("invocation_cpu","finished")), "unsettled result mismatch")
    else:
        save(final,result)
    save(checkpoint,dict(id=token,sha=sha(final),admission=sha(pin)))
    state.update(state="diagnose" if outcome.get("gate") is False else "verified",
                 heartbeat=utc(),report=sha(final))
    save(LOCAL/"STATUS.json",state)
    print(stage,state["state"],state["complete"],state["report"],flush=True)
    return read(final)


def main():
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan",action="store_true")
    mode.add_argument("--register",action="store_true")
    mode.add_argument("--work",action="store_true")
    args=parser.parse_args()
    authorize()
    if args.plan:
        print(free_capacity(),shutil.disk_usage(archive()).free, q.status(LOCAL))
        return
    if args.register:
        with q.exclusive(HOME/"registration.lock"):
            register()
        return
    with q.exclusive(HOME/"build.lock"):
        spec,token,keys=binding()
        if (LOCAL/"primary/settled.json").exists():
            raise ValueError("A1 already settled")
        try:
            previous, choice = None, None
            for stage in STAGES:
                result=one_stage(stage,spec,token,keys,choice,previous)
                previous=sha(OUT/("A1_"+stage.upper()+".json"))
                if stage=="pilot":
                    choice=result["outcome"]["choice"]
        except BaseException as exc:
            state=q.status(LOCAL)
            save(LOCAL/"STATUS.json",dict(state,state="fault",error=str(exc),heartbeat=utc()))
            raise


if __name__=="__main__":
    main()
