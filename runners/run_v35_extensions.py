"""Bounded V35 follow-ons. Reuse the opening admission guard, cost book and exclusive slot."""
import argparse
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
    CUTOFF,DOC,LOCAL,OUT,PHASES,SRC,admit,digest,encode,now,read,write)
from runners.run_v35 import ledger,slot,priority,receipt,payload
from runners.report_v35 import load

ROOT=Path(__file__).resolve().parents[1]
ORDER=[("D-return",None,None)]+[(f"X{j:02d}-{idx}",j,noise)
    for idx,noise in enumerate((.5,.25,1.)) for j in range(12)]
JOB={item[0]:item[1:] for item in ORDER}
STORE=OUT/"extensions"
THIS=Path("runners/run_v35_extensions.py")


def sources(key):
    files=[DOC/name for name in ("PACKET.md","README.md","DESIGN_CHECK.md","EXTENSIONS.md")]
    files.extend([THIS,Path("runners/run_v35.py"),Path("runners/report_v35.py")])
    modules=["__init__","protocol","stats"]
    modules+=["restore","exact"] if key=="D-return" else ["extend","world","rates"]
    files.extend(SRC/(name+".py") for name in modules)
    return {p.as_posix():digest(p) for p in files}


def freeze(key):
    folder=LOCAL/"extra"/key
    pins=sources(key)
    snap=folder/"source"
    if not (folder/"pins.json").is_file():
        for name in pins:
            dest=snap/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(name,dest)
        for sub in ("runners","ghostscale","ghostscale/validation","ghostscale/validation/soundingline"):
            (snap/sub/"__init__.py").touch()
        write(folder/"pins.json",pins,new=True)
    assert read(folder/"pins.json")==pins and all(digest(snap/name)==d for name,d in pins.items())
    return folder


def worker(key,phase,uid):
    root=Path("..")
    folder=root/uid
    proc=priority()
    assert __debug__ and Path.cwd()==ROOT and sources(key)==read(root/"pins.json")
    from threadpoolctl import threadpool_info
    name="restore" if key=="D-return" else "extend"
    mod=import_module("ghostscale.validation.soundingline.v35."+name)
    assert Path(mod.__file__).resolve().is_relative_to(ROOT)
    begun=time.perf_counter()
    if phase=="check":
        data=mod.controls()
    elif phase=="verify":
        assert receipt(root,"primary")["aggregate"]==receipt(root,"replay")["aggregate"]
        data=mod.verify(payload(root,"primary"))
    else:
        args=[] if key=="D-return" else list(JOB[key])
        data=mod.measure("pilot" if phase=="pilot" else "primary",*args)
        if phase=="pilot":
            assert data["opportunities"]["enriched"]>=.25
            mod.verify(data)
    pools=[m["num_threads"] for m in threadpool_info()]
    assert pools and max(pools)==1 and os.environ["CUDA_VISIBLE_DEVICES"]=="-1"
    assert sources(key)==read(root/"pins.json")
    write(folder/"data.json",data,new=True)
    write(folder/"done.json",dict(id=uid,phase=phase,pins=digest(root/"pins.json"),
          aggregate=digest(folder/"data.json"),cpu=time.process_time(),seconds=time.perf_counter()-begun,
          pools=pools,priority="below normal",gpu=False,pid=proc.pid,created=proc.create_time()),new=True)


def phase_run(key,phase,root):
    if receipt(root,phase):
        return
    if (LOCAL/"STOP").exists():
        raise RuntimeError("stop requested")
    wall=300 if key=="D-return" or phase in ("check","pilot","verify") else 900
    account="protected" if phase in ("replay","verify") else "DEF"
    clock=time.time()
    budget=ledger()
    if phase in ("check","pilot","primary"):
        if clock+2*900+3*300>=CUTOFF["science"] or budget["protected"]+1300>20*3600:
            raise RuntimeError("insufficient replay reserve")
    admit(clock,wall+5,budget,account,phase,shutil.disk_usage(LOCAL).free)
    failed=[read(p) for p in (LOCAL/"cost").glob(key+"_"+phase+"_*.json")]
    if failed:
        raise RuntimeError("reconcile incomplete previous attempt before retry")
    uid=key+"_"+phase+"_"+uuid.uuid4().hex[:12]
    folder=root/uid
    folder.mkdir()
    path=LOCAL/"cost"/(uid+".json")
    status=dict(id=uid,job=key,phase=phase,account=account,state="reserved",charged=wall+5,
                started=now(),controller=os.getpid(),gear=1)
    write(path,status,new=True)
    env=os.environ.copy()
    env.update({k+"_NUM_THREADS":"1" for k in ("OMP","OPENBLAS","MKL","NUMEXPR","NUMBA","BLIS")})
    env.update(CUDA_VISIBLE_DEVICES="-1",PYTHONNOUSERSITE="1")
    args=[sys.executable,"-B","-m","runners.run_v35_extensions","--worker",key,phase,uid]
    flags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0
    t=time.monotonic()
    with (folder/"worker.log").open("xb") as log:
        child=subprocess.Popen(args,env=env,cwd=root/"source",creationflags=flags,stdout=log,stderr=subprocess.STDOUT)
        status.update(pid=child.pid,created=psutil.Process(child.pid).create_time())
        write(path,status)
        while child.poll() is None:
            write(LOCAL/"STATUS.json",dict(**status,heartbeat=now()))
            if time.monotonic()-t>=wall or (LOCAL/"STOP").exists():
                child.terminate()
                child.wait()
                break
            try:
                child.wait(timeout=4)
            except subprocess.TimeoutExpired:
                pass
    elapsed=time.monotonic()-t
    if child.returncode or not (folder/"done.json").is_file():
        status.update(state="failed",finished=now(),charged=min(wall+5,elapsed+5))
        write(path,status)
        write(LOCAL/"STATUS.json",status)
        raise RuntimeError((folder/"worker.log").read_text(errors="replace")[-1600:] or "worker stopped")
    r=read(folder/"done.json")
    assert r["id"]==uid and r["aggregate"]==digest(folder/"data.json")
    assert read(root/"pins.json")==sources(key)
    write(root/(phase+".json"),r,new=True)
    status.update(state="complete",finished=now(),charged=r["cpu"]+2,elapsed=elapsed,worker_pid=r["pid"])
    write(path,status)
    write(LOCAL/"STATUS.json",status)
    print(key,phase,"cpu",r["cpu"],"wall",round(elapsed,2),flush=True)


def verified(key):
    path=STORE/(key+"_VALIDITY.json")
    if not path.exists():
        return False
    v=read(path)
    assert v["verified"] and v["source"]==sources(key)
    assert v["aggregate"]==digest(STORE/(key+"_CELLS.json"))
    assert v["phases"][2]["aggregate"]==v["phases"][3]["aggregate"]==v["aggregate"]
    return True


def collect_progress():
    done=[k for k in JOB if verified(k)]
    prior=ledger()
    times=[]
    for k in done:
        if k.startswith("X"):
            times.append(sum(s["seconds"] for s in read(STORE/(k+"_VALIDITY.json"))["phases"]))
    seconds=(len(JOB)-len(done))*max(times) if times else None
    remaining=max(0,CUTOFF["starts"]-time.time())
    record=dict(as_of=now(),verified=done,pending=[k for k in JOB if k not in done],
                charged_cpu_seconds=prior,remaining_science_start_seconds=remaining,
                projected_remaining_measured_work_seconds=seconds,
                threefold_inventory_shortfall_seconds=max(0,3*remaining-seconds) if times else None,
                schedule=ORDER,earliest_cutoff=CUTOFF["starts"],gear=1)
    write(STORE/"QUEUE.json",record)
    return record


def run(count):
    assert __debug__ and Path.cwd()==ROOT
    priority()
    with slot(LOCAL):
        for f in "ABCDE":
            load(f)
        progress=collect_progress()
        for key in progress["pending"][:count]:
            root=freeze(key)
            for phase in PHASES:
                phase_run(key,phase,root)
            records=[receipt(root,p) for p in PHASES]
            data=payload(root,"primary")
            proof=dict(verified=True,job=key,source=read(root/"pins.json"),aggregate=records[2]["aggregate"],
                       checks=payload(root,"check"),reconstruction=payload(root,"verify"),
                       phases=[{k:r[k] for k in ("phase","cpu","seconds","pools","gpu","priority","aggregate")}
                               for r in records])
            for name,obj in (("CELLS",data),("VALIDITY",proof)):
                path=STORE/f"{key}_{name}.json"
                if path.exists():
                    assert path.read_bytes()==encode(obj)
                else:
                    write(path,obj,new=True)
            assert verified(key)
            progress=collect_progress()
            print("verified",key,"remaining",len(progress["pending"]),flush=True)
        print("charges",ledger(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--worker",nargs=3,help=argparse.SUPPRESS)
    p.add_argument("--count",type=int,default=1,choices=range(1,len(ORDER)+1))
    args=p.parse_args()
    if args.worker:
        worker(*args.worker)
    else:
        run(args.count)
