"""Single-slot V35 admission, frozen execution, restart and verified export."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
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
    CUTOFF, DOC, IDS, LOCAL, OPEN, OUT, PHASES, SRC, UNITS, admit, digest, encode, now, read, write)

MODULE = "ghostscale.validation.soundingline.v35."
BIND = {"A": ["exact"], "B": ["exact","stats"], "C": ["stats"],
        "D": ["world","stats","rates"], "E": ["world","stats","rates"], "F": ["stats","world"],
        "G": ["stats","world"], "H": ["stats","world"], "I": ["stats","world"]}
HERE = Path(__file__).resolve().parents[1]
WALL = dict(check=180, pilot=300, primary=1800, replay=1800, verify=300)


def sources(f):
    paths = [DOC / p for p in ("PACKET.md","README.md","DESIGN_CHECK.md")]
    paths.extend(SRC / (name+".py") for name in ["__init__", "protocol", f.lower(), *BIND[f]])
    paths.append(Path("runners/run_v35.py"))
    if f == "A":
        paths.append(SRC.parent / "v33/agents.py")
    if (DOC / f"PLAN_{f}.md").exists():
        paths.append(DOC / f"PLAN_{f}.md")
    return {p.as_posix():digest(p) for p in paths}


def prepare(f):
    pins = sources(f)
    root = LOCAL / "capsules" / (f+"-"+sha256(encode(pins)).hexdigest()[:20])
    snap = root / "source"
    if not (root / "pins.json").exists():
        for p in pins:
            dest = snap / p
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
        for pkg in ("runners","ghostscale","ghostscale/validation","ghostscale/validation/soundingline",
                    "ghostscale/validation/soundingline/v33"):
            (snap/pkg).mkdir(parents=True, exist_ok=True)
            (snap/pkg/"__init__.py").touch()
        write(root / "pins.json", pins, new=True)
    assert read(root / "pins.json") == pins and all(digest(snap/k)==h for k,h in pins.items())
    return root


def receipt(root, phase):
    path = root/(phase+".json")
    if not path.is_file():
        return None
    result = read(path)
    assert result["pins"] == digest(root/"pins.json") and result["phase"] == phase
    assert result["aggregate"] == digest(root / result["id"] / "data.json")
    return result


def payload(root, phase):
    r = receipt(root, phase)
    if not r:
        raise RuntimeError("missing predecessor "+phase)
    return read(root / r["id"] / "data.json")


def priority():
    proc = psutil.Process()
    if os.name == "nt":
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        if proc.nice() != psutil.BELOW_NORMAL_PRIORITY_CLASS:
            raise RuntimeError("priority unavailable")
    return proc


def worker(f, phase, run_id):
    root = Path("..")
    folder = root / run_id
    proc = priority()
    assert __debug__ and HERE == Path.cwd()
    assert sources(f) == read(root/"pins.json")
    from threadpoolctl import threadpool_info
    mod = import_module(MODULE+f.lower())
    assert Path(mod.__file__).resolve().is_relative_to(HERE)
    start = time.perf_counter()
    if phase == "check":
        result = mod.controls()
    elif phase == "verify":
        assert receipt(root,"primary")["aggregate"] == receipt(root,"replay")["aggregate"]
        result = mod.verify(payload(root,"primary"))
    else:
        result = mod.measure("primary" if phase=="replay" else phase)
        assert set(result["units"]) <= set(IDS)
        if phase == "pilot":
            mod.verify(result)
    duration = time.perf_counter()-start
    pools = [x["num_threads"] for x in threadpool_info()]
    assert all(v==1 for v in pools) and os.environ["CUDA_VISIBLE_DEVICES"]=="-1"
    assert sources(f)==read(root/"pins.json")
    write(folder/"data.json", result, new=True)
    write(folder/"done.json", dict(id=run_id, phase=phase, pins=digest(root/"pins.json"),
          aggregate=digest(folder/"data.json"), cpu=time.process_time(), seconds=duration,
          pools=pools, priority="below normal", gpu=False, finished=now(), pid=proc.pid,
          created=proc.create_time()), new=True)


def alive(pid, created):
    try:
        return abs(psutil.Process(pid).create_time()-created) < .01
    except psutil.NoSuchProcess:
        return False


@contextmanager
def slot(folder):
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"owner.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def ledger():
    total = {"protected":300.}
    for path in sorted((LOCAL/"cost").glob("*.json")):
        bill = read(path)
        account = bill["account"]
        total[account] = total.get(account,0.)+bill["charged"]
        if bill["state"] == "reserved" and "pid" in bill and alive(bill["pid"],bill["created"]):
            raise RuntimeError("a previous worker is still running")
    return total


def export(f, root):
    current = [receipt(root, p) for p in PHASES]
    assert all(current)
    data = payload(root, "primary")
    assert current[2]["aggregate"] == current[3]["aggregate"]
    v = dict(family=f, verified=True, base=OPEN, gear=1, source=read(root/"pins.json"),
             full_replay=True, aggregate=current[2]["aggregate"], check=payload(root,"check"),
             verification=payload(root,"verify"), pilot_excluded=True,
             phases=[{k:r[k] for k in ("phase","aggregate","cpu","seconds","priority","gpu","pools")}
                     for r in current])
    for name, obj in (("CELLS",data),("VALIDITY",v)):
        dest = OUT / f"{f}_{name}.json"
        if dest.exists():
            if dest.read_bytes()!=encode(obj):
                raise RuntimeError("preserve prior export and assign a new unit")
        else:
            write(dest,obj,new=True)


def dispatch(f, phase, root):
    if receipt(root, phase):
        print(f, phase, "resume: verified existing receipt")
        return
    previous = PHASES.index(phase)
    if previous:
        payload(root, PHASES[previous-1])
    if (LOCAL/"STOP").exists():
        raise RuntimeError("admission paused")
    prior = ledger()
    attempts = [read(p) for p in (LOCAL/"cost").glob(f+"-*.json")]
    failed = [v for v in attempts if v["state"] in ("failed","reserved")]
    if len(failed) > 2:
        raise RuntimeError("review failed-attempt ceiling")
    if any(j["phase"]==phase and j["state"]=="complete" for j in attempts):
        raise RuntimeError("completed predecessor exists outside this receipt set, reconcile before launch")
    budget = "protected" if phase in ("replay","verify") else next(k for k in ("ABC","DEF","GHI") if f in k)
    if any(v["phase"] == phase for v in failed):
        budget = "repairs"
    wall = WALL[phase]
    if phase in ("pilot","primary") and time.time()+wall+WALL["replay"]+WALL["verify"]>=CUTOFF["science"]:
        raise RuntimeError("no time for a complete comparison")
    if phase == "primary" and prior["protected"]+WALL["replay"]+WALL["verify"]>20*3600:
        raise RuntimeError("protect replay and filing")
    admit(time.time(), wall+5, prior, budget, phase, shutil.disk_usage(LOCAL).free)
    env = os.environ.copy()
    for k in ("OMP","MKL","OPENBLAS","NUMBA","NUMEXPR","BLIS","VECLIB"):
        env[k+"_NUM_THREADS"]="1"
    env["CUDA_VISIBLE_DEVICES"]="-1"
    env["PYTHONNOUSERSITE"]="1"
    uid = f+"-"+phase+"-"+uuid.uuid4().hex[:12]
    folder = root/uid
    folder.mkdir()
    cost = LOCAL/"cost"/(uid+".json")
    bill = dict(id=uid, family=f, phase=phase, state="reserved", started=now(), account=budget,
                charged=wall+5, capsule=root.name)
    write(cost,bill,new=True)
    flags = subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0
    args = [sys.executable,"-B","-m","runners.run_v35",f,"--phase",phase,"--worker",uid]
    begun = time.monotonic()
    with (folder/"worker.log").open("xb") as log:
        child = subprocess.Popen(args, cwd=root/"source",env=env,stdout=log,stderr=subprocess.STDOUT,
                                 creationflags=flags)
        bill.update(pid=child.pid,created=psutil.Process(child.pid).create_time())
        write(cost,bill)
        while child.poll() is None:
            write(LOCAL/"STATUS.json",dict(**bill, heartbeat=now(), controller=os.getpid(), gear=1))
            if time.monotonic()-begun > wall or (LOCAL/"STOP").exists():
                child.terminate()
                child.wait()
                break
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
    elapsed = time.monotonic()-begun
    if child.returncode or not (folder/"done.json").exists():
        bill.update(state="failed",elapsed=elapsed,finished=now(),charged=min(wall+5,elapsed+5))
        write(cost,bill)
        write(LOCAL/"STATUS.json",bill)
        raise RuntimeError((folder/"worker.log").read_text(errors="replace")[-1800:] or "worker stopped")
    result = read(folder/"done.json")
    assert result["id"]==uid and result["aggregate"]==digest(folder/"data.json")
    assert sources(f)==read(root/"pins.json")
    write(root/(phase+".json"),result,new=True)
    bill.update(state="complete",elapsed=elapsed,charged=result["cpu"]+2,finished=now(),
                worker_pid=result["pid"],worker_created=result["created"])
    write(cost,bill)
    write(LOCAL/"STATUS.json",bill)
    print(f,phase,uid,"cpu",result["cpu"],"pools",result["pools"],"elapsed",round(elapsed,2),flush=True)


def run(f, through):
    if not __debug__ or Path.cwd()!=HERE:
        raise RuntimeError("run at repository root with checks enabled")
    priority()
    with slot(LOCAL):
        ledger()
        root = prepare(f)
        for phase in PHASES[:PHASES.index(through)+1]:
            dispatch(f,phase,root)
        if through=="verify":
            export(f,root)
        print("charged",ledger())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("family",choices=list(UNITS))
    p.add_argument("--phase",choices=PHASES,default="verify")
    p.add_argument("--worker",help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        worker(args.family,args.phase,args.worker)
    else:
        run(args.family,args.phase)
