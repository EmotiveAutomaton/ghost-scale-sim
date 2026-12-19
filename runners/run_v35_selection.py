"""One bounded extension for development-selected commands plus a separate cost probe."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import time
import uuid

import psutil

from ghostscale.validation.soundingline.v35.protocol import (
    CUTOFF,DOC,LOCAL,OUT,PHASES,SRC,admit,digest,encode,now,read,write)
from runners.run_v35 import ledger,slot,priority,receipt,payload

ROOT=Path(__file__).resolve().parents[1]
JOB=LOCAL/"selection"
STORE=OUT/"extensions"
ORDER=(*PHASES,"profile")


def sources():
    files=[DOC/k for k in ("README.md","PACKET.md","SPLIT_PLAN.md","DESIGN_CHECK.md")]
    files+=[SRC/(k+".py") for k in ("__init__","stats","protocol","world","rates","frontier")]
    files+=[Path("runners/run_v35.py"), Path("runners/run_v35_selection.py")]
    return {p.as_posix():digest(p) for p in files}


def worker(phase,uid):
    proc=priority()
    from threadpoolctl import threadpool_info
    from ghostscale.validation.soundingline.v35 import frontier
    base=Path("..")
    assert ROOT==Path.cwd() and __debug__ and Path(frontier.__file__).resolve().is_relative_to(ROOT)
    assert sources()==read(base/"pins.json")
    start=time.monotonic()
    if phase=="verify":
        assert receipt(base,"primary")["aggregate"]==receipt(base,"replay")["aggregate"]
        data=frontier.verify(payload(base,"primary"))
    elif phase=="check":
        data=frontier.controls()
    elif phase=="profile":
        data=frontier.profile()
    else:
        data=frontier.measure("pilot" if phase=="pilot" else "primary")
        if phase=="pilot":
            assert data["opportunities"]["enriched"]>=.25
            frontier.verify(data)
    path=base/uid
    pools=[m["num_threads"] for m in threadpool_info()]
    assert pools and max(pools)==1 and os.environ["CUDA_VISIBLE_DEVICES"]=="-1"
    assert sources()==read(base/"pins.json")
    write(path/"data.json",data,new=True)
    write(path/"done.json",dict(id=uid,phase=phase,pins=digest(base/"pins.json"),cpu=time.process_time(),
          aggregate=digest(path/"data.json"),pid=proc.pid,pools=pools,seconds=time.monotonic()-start),new=True)


def run():
    priority()
    assert ROOT==Path.cwd() and __debug__
    with slot(LOCAL):
        pins=sources()
        snap=JOB/"source"
        if not (JOB/"pins.json").exists():
            for name in pins:
                dst=snap/name
                dst.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(name,dst)
            for sub in ("runners","ghostscale","ghostscale/validation","ghostscale/validation/soundingline"):
                (snap/sub/"__init__.py").touch()
            write(JOB/"pins.json",pins,new=True)
        assert read(JOB/"pins.json")==pins
        env=os.environ.copy()
        env.update({k+"_NUM_THREADS":"1" for k in ("OMP","OPENBLAS","MKL","NUMEXPR","NUMBA","BLIS")})
        env.update(CUDA_VISIBLE_DEVICES="-1",PYTHONNOUSERSITE="1")
        flags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0
        for phase in ORDER:
            if receipt(JOB,phase):
                continue
            if (LOCAL/"STOP").exists() or list((LOCAL/"cost").glob("S_"+phase+"_*.json")):
                raise RuntimeError("reconcile previous attempt or pause")
            account="protected" if phase in ("replay","verify","profile") else "DEF"
            prior=ledger()
            assert prior["protected"]+1800<72000 and time.time()+3600<CUTOFF["starts"]
            admit(time.time(),605,prior,account,phase,shutil.disk_usage(LOCAL).free)
            uid="S_"+phase+"_"+uuid.uuid4().hex[:12]
            folder=JOB/uid
            folder.mkdir()
            record=LOCAL/"cost"/(uid+".json")
            bill=dict(id=uid,job="selection",controller=os.getpid(),phase=phase,started=now(),
                      account=account,state="reserved",charged=605,gear=1)
            write(record,bill,new=True)
            args=[sys.executable,"-B","-m","runners.run_v35_selection",phase,uid]
            started=time.monotonic()
            with (folder/"worker.log").open("xb") as log:
                p=subprocess.Popen(args,cwd=snap,env=env,creationflags=flags,stdout=log,stderr=subprocess.STDOUT)
                bill.update(pid=p.pid,created=psutil.Process(p.pid).create_time())
                write(record,bill)
                while p.poll() is None:
                    write(LOCAL/"STATUS.json",dict(**bill,heartbeat=now()))
                    if time.monotonic()-started>=600 or (LOCAL/"STOP").exists():
                        p.terminate()
                        p.wait()
                        break
                    try:
                        p.wait(timeout=4)
                    except subprocess.TimeoutExpired:
                        pass
            if p.returncode:
                bill.update(state="failed",charged=min(605,time.monotonic()-started+5),finished=now())
                write(record,bill)
                write(LOCAL/"STATUS.json",bill)
                raise RuntimeError((folder/"worker.log").read_text(errors="replace")[-1800:])
            r=read(folder/"done.json")
            assert r["id"]==uid and r["aggregate"]==digest(folder/"data.json") and sources()==pins
            write(JOB/(phase+".json"),r,new=True)
            bill.update(state="complete",charged=r["cpu"]+2,worker_pid=r["pid"],finished=now())
            write(record,bill)
            write(LOCAL/"STATUS.json",bill)
            print(phase,r["cpu"],r["pools"],flush=True)
        phases=[receipt(JOB,k) for k in ORDER]
        proof=dict(verified=True,gear=1,source=pins,check=payload(JOB,"check"),verification=payload(JOB,"verify"),
                   phases=[{k:v[k] for k in ("phase","cpu","seconds","aggregate","pools")} for v in phases])
        for label,z in (("CELLS",payload(JOB,"primary")),("PROFILE",payload(JOB,"profile")),("VALIDITY",proof)):
            p=STORE/f"selection_{label}.json"
            if p.exists():
                assert p.read_bytes()==encode(z)
            else:
                write(p,z,new=True)
        print("charges",ledger())


if __name__=="__main__":
    if len(sys.argv)==3:
        worker(*sys.argv[1:])
    elif len(sys.argv)==1:
        run()
    else:
        raise SystemExit("use no arguments")
