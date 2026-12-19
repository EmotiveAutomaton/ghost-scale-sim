"""One frozen fit, two transfers, atomic checkpoints and a fresh replay."""
import importlib
import os
from pathlib import Path
import time
from .protocol import (PANELS, TRANSFERS, SEEDS, encode, read, digest, save, check_trace,
                       validate, ensure_live, sha)


def run_one(job, path, before=None):
    ensure_live()
    family = job["family"]
    if family not in tuple("ABCDEFGHI"):
        raise ValueError("unknown family")
    unit = importlib.import_module("."+family.lower(), __package__)
    SEEDS.clear()
    _, blocks, n = PANELS[job["stage"]]
    identity = digest(encode(job))
    path.mkdir(parents=True,exist_ok=True)
    file = path/"model.json"
    times = {}
    start = time.perf_counter()
    if not file.exists():
        fitted = unit.fit(job)
        save(file,dict(identity=identity,model=fitted,keys={str(k):v.decode() for k,v in SEEDS.items()}))
    checkpoint = read(file)
    if checkpoint["identity"] != identity:
        raise ValueError("stale fit")
    model = checkpoint["model"]
    keys = checkpoint["keys"]
    SEEDS.update({int(k):v.encode() for k,v in keys.items()})
    times["model_load_and_fit_s"] = time.perf_counter()-start
    rows = []
    start = time.perf_counter()
    for transfer in TRANSFERS:
        for block in range(blocks):
            ensure_live()
            fp = path/f"{transfer}-{block:02d}.json"
            if not fp.exists():
                trace = unit.evaluate(job,model,transfer,block,n)
                row = dict(transfer=transfer,block=block,n=n,means=check_trace(trace,n),trace=trace)
                save(fp,dict(identity=identity,row=row,sha=digest(encode(row)),
                             keys={str(k):v.decode() for k,v in SEEDS.items() if str(k) not in keys}))
            record = read(fp)
            row = record["row"]
            if record["identity"] != identity or record["sha"] != digest(encode(row)):
                raise ValueError("stale block")
            for k,v in record["keys"].items():
                if SEEDS.setdefault(int(k),v.encode()) != v.encode():
                    raise ValueError("seed collision")
                keys[k] = v
            rows.append(row)
            if before:
                before(len(rows))
    times["score_checkpoint_s"] = time.perf_counter()-start
    scientific = dict(identity=identity,family=family,stage=job["stage"],rep=job["rep"],
                      variant=job["variant"],model=model,model_sha=digest(encode(model)),
                      rows=rows,seeds={str(k):v.decode() for k,v in SEEDS.items()})
    save(path/"payload.json",scientific)
    return times


def execute(job, root):
    import psutil
    import numpy as np
    import threadpoolctl
    from runners.check_v36 import verify_files
    handle = psutil.Process()
    if os.name == "nt":
        handle.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        assert handle.nice() == psutil.BELOW_NORMAL_PRIORITY_CLASS
    pools = threadpoolctl.threadpool_info()
    if any(p["num_threads"] != 1 for p in pools):
        raise RuntimeError("thread excess")
    measurements = []
    for i in (range(3) if job["stage"]=="pilot" else range(1)):
        work = dict(job)
        if job["stage"]=="pilot":
            work["rep"] = i
            work["variant"] += f"-excluded{i}"
        destination = root/f"pilot{i}" if job["stage"]=="pilot" else root
        start, cpu = time.perf_counter(), time.process_time()
        fit = run_one(work,destination/"fit")
        fit_wall = time.perf_counter()-start
        replay = run_one(work,destination/"replay")
        tick = time.process_time()
        check = verify_files(destination,digest(encode(work)))
        verify_cpu = time.process_time()-tick
        save(destination/"proof.json",check)
        mem = handle.memory_info()
        retained = sum(f.stat().st_size for f in destination.rglob("*") if f.is_file())
        measurements.append(dict(**check,fit=fit,replay=replay,fit_wall=fit_wall,
            cpu=time.process_time()-cpu,verify_cpu=verify_cpu,wall=time.perf_counter()-start,
            peak_commit=getattr(mem,"peak_pagefile",mem.vms),peak_rss=getattr(mem,"peak_wset",mem.rss),
            retained=retained,temporary_peak_bound=retained,device_seconds=0))
    save(root/"complete.json",dict(identity=digest(encode(job)),timings=measurements,
         cpu=sum(x["cpu"] for x in measurements),pid=os.getpid(),created=handle.create_time(),
         pools=[p["num_threads"] for p in pools],priority=handle.nice()))
