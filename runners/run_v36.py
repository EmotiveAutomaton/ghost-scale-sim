"""Single V36 dispatcher. Worker imports run from a source-hashed capsule."""
import argparse
import contextlib
import importlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import psutil

from ghostscale.validation.soundingline.v36.protocol import (
    BUDGET, FAMILIES, FLOOR, LIMIT, PACKET, PANELS, PARK, START, T0, TRANSFERS,
    admit, digest, encode, read, save, sha, validate)
from ghostscale.validation.soundingline.v36.bank import bank, grid_hash

BASE = Path(__file__).resolve().parents[1]
DOC = Path("docs/versions/v36-paragons-and-overlays")
SCI = Path("ghostscale/validation/soundingline/v36")
ORDER = "GFA BCDEHI".replace(" ","")
THREADS = ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS",
           "NUMBA_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS")
OPTIONS = {"A":["rate0","rate1","rate3","rate4"],"B":["ent0.001","ent0.005","ent0.02","ent0.1"]}


def paths():
    local = BASE.parent/".local"
    home = local/"v36"
    policy = read(local/"STORAGE_POLICY.json")
    return home, Path(policy["evidence_root"])/"runs"/"v36-20261219"


def check_clock(home):
    import datetime
    start = datetime.datetime.fromisoformat((home/"T0.utc").read_text().strip()).timestamp()
    if abs(start-T0)>.001 or sha(BASE/DOC/"PACKET.md")!=PACKET:
        raise ValueError("start or packet changed")
    return dict(t0=T0,new_starts_before=START,park=PARK,now=time.time(),open=T0<=time.time()<START)


def inputs(family):
    if family not in tuple(FAMILIES):
        raise ValueError("unknown family")
    common = ["__init__","protocol","bank","shard","common","fixtures","stats",family.lower()]
    if family in "AB":
        common.extend(["world","codec","fit"])
    files = [SCI/(k+".py") for k in common]
    files += [Path("runners")/(k+".py") for k in ("run_v36","check_v36")]
    files += [DOC/"DESIGN_CHECK.md", DOC/"PACKET.md"]
    for name in ("runners","ghostscale","ghostscale/validation","ghostscale/validation/soundingline"):
        p = Path(name)/"__init__.py"
        if (BASE/p).is_file():
            files.append(p)
    return {p.as_posix():sha(BASE/p) for p in files}


def capsule(home, family):
    pins = inputs(family)
    token = digest(encode(pins))
    path = home/"capsules"/token
    if not (path/"pins.json").is_file():
        for name in pins:
            dst = path/name
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(BASE/name,dst)
        save(path/"pins.json",pins)
    audit(path,token)
    return token


def audit(path, token):
    pins = read(path/"pins.json")
    if digest(encode(pins))!=token or any(sha(path/k)!=v for k,v in pins.items()):
        raise ValueError("changed source capsule")


def jobs(registrations):
    out = []
    for rank, entries in enumerate([[(f,"core") for f in ORDER],
                                    [(f,v) for f in OPTIONS for v in OPTIONS[f]]]):
        for stage, (count,blocks,n) in PANELS.items():
            for rep in range(count):
                for family,variant in entries:
                    if family not in registrations:
                        continue
                    name = f"{family}-{variant}-{stage}-{rep:02d}"
                    out.append(dict(id=name,version="V36",packet=PACKET,family=family,
                        variant=variant,stage=stage,rep=rep,transfers=TRANSFERS,
                        blocks=blocks,n=n,design=registrations[family],grid=grid_hash_cached(),
                        phases=["check","excluded","fit","replay","verify"],rank=rank))
    return out


def grid_hash_cached():
    if not hasattr(grid_hash_cached,"value"):
        grid_hash_cached.value=grid_hash()
    return grid_hash_cached.value


def dependencies(j):
    stage = j["stage"]
    prefix = j["family"]+"-"+j["variant"]+"-"
    if stage=="pilot":
        return []
    if stage=="screen":
        return [prefix+"pilot-00"]
    return [prefix+f"screen-{i:02d}" for i in range(4)]


def loads(home):
    return read(home/"ledger.json") if (home/"ledger.json").exists() else dict(
        setup=0.,used={"science":0.,"protected":0.},attempts=[],finished={},held={},registrations={})


def records(ledger,bulk,deep=False):
    from runners.check_v36 import verify_files
    for name,record in ledger["finished"].items():
        root = bulk/record["relative"]
        receipt = root/"complete.json"
        if sha(receipt)!=record["receipt_sha"] or read(receipt)["identity"]!=record["identity"]:
            raise ValueError("changed receipt "+name)
        for i,m in enumerate(read(receipt)["timings"]):
            dest = root/f"pilot{i}" if record["job"]["stage"]=="pilot" else root
            if deep:
                answer = verify_files(dest,m["identity"])
                validate(answer,{k:m[k] for k in answer})
            yield dict(**m,job=record["job"],relative=dest.relative_to(bulk).as_posix())


def verified(home,bulk,deep=False):
    yield from records(loads(home),bulk,deep)


def alive(pid,created):
    try:
        p=psutil.Process(pid)
        return abs(p.create_time()-created)<.1 and p.is_running()
    except psutil.NoSuchProcess:
        return False


@contextlib.contextmanager
def owner(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name=="nt":
                msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(handle,fcntl.LOCK_UN)


def priority():
    for key in THREADS:
        os.environ[key]="1"
    os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    os.environ.pop("PYTHONPATH",None)
    if os.name=="nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)


def workers(home, requested):
    control=read(home/"control.json")
    if (control["gear"]!=2 or control["gpu"] or control["packet"]!=PACKET or
        control["cutoff"]!=START or control["workers"] not in (1,2) or (home/"STOP").exists()):
        return 0
    if min(psutil.virtual_memory().available,psutil.swap_memory().free+psutil.virtual_memory().available)<3*2**30:
        return 0
    return min(2,control["workers"],requested)


def estimate(job,ledger):
    rows=[r for r in ledger["finished"].values() if r["job"]["family"]==job["family"]
          and r["job"]["variant"]==job["variant"]]
    same=[r for r in rows if r["job"]["stage"]==job["stage"]]
    if same:
        times=[r["wall"] for r in same]
        return min(times),max(times)*1.25+2.
    if not rows:
        return 0.,180.
    prior=[q["wall"] for r in rows for q in r["measurements"]]
    # Provisional schedules only. Never count an unmeasured class as ready hours.
    factor=12 if job["stage"]=="screen" else (96 if job["family"] in "ABF" else 24)
    return 0.,max(20.,max(prior)*factor*1.25+4.)


def qualified(roster,ledger,active):
    done=set(ledger["finished"])
    busy={a["job"]["id"] for a in active}
    return [j for j in roster if j["id"] not in done|busy and
            j["family"] not in ledger["held"] and all(k in done for k in dependencies(j))]


def admission(home,bulk,ledger,active,job):
    if not bulk.is_dir() or not home.is_dir() or not os.access(bulk,os.R_OK|os.W_OK):
        raise ValueError("evidence volume")
    free=shutil.disk_usage(bulk).free
    if shutil.disk_usage(home).free < FLOOR:
        raise ValueError("local capacity")
    _,upper=estimate(job,ledger)
    held=sum(r["reserved"] for r in active)
    retained=sum(r.get("bytes",0) for r in ledger["attempts"])
    admit(time.time(),ledger["used"],dict(science=held+upper,protected=(len(active)+1)*15.),
          free,retained,workers(home,2))
    return upper


def start(home,bulk,ledger,job,reserved):
    token=job["design"]
    path=home/"capsules"/token
    audit(path,token)
    if digest(encode(inputs(job["family"])))!=token:
        raise ValueError("changed inputs "+job["family"])
    key=job["id"]
    attempts=[a for a in ledger["attempts"] if a["job"]["id"]==key]
    if attempts and attempts[-1]["state"]=="interrupted":
        relative=attempts[-1]["relative"]
    else:
        relative=key+f"/try-{len(attempts):02d}"
    root=bulk/relative
    root.mkdir(parents=True,exist_ok=True)
    rec=dict(job=job,identity=digest(encode(job)),relative=relative,started=time.time(),
             reserved=reserved,state="starting",attempt=len(attempts))
    ledger["attempts"].append(rec)
    save(home/"ledger.json",ledger)
    save(root/"job.json",job)
    save(root/"lease.json",dict(controller=os.getpid(),created=psutil.Process().create_time(),
         identity=rec["identity"],expires=PARK,attempt=rec["attempt"]))
    env=dict(os.environ,V36_STOP=str(home/"STOP"))
    with (home/"workers.log").open("ab") as log:
        proc=subprocess.Popen([sys.executable,"-B","-m","runners.run_v36","--child",str(root),
                                "--token",token],cwd=path,env=env,stdout=log,stderr=log,
                               creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    rec.update(pid=proc.pid,created=psutil.Process(proc.pid).create_time(),state="live")
    save(home/"ledger.json",ledger)
    return proc,rec


def settle(home,bulk,ledger,a,code):
    if a["state"] not in ("live","starting"):
        raise ValueError("double charge")
    root=bulk/a["relative"]
    name=a["job"]["id"]
    wall=time.time()-a["started"]
    charged=wall
    protected=0.
    a.update(wall=wall,exit=code,ended=time.time(),bytes=sum(p.stat().st_size for p in root.rglob("*") if p.is_file()))
    try:
        if code:
            raise RuntimeError("worker exit "+str(code))
        r=read(root/"complete.json")
        if r["identity"]!=a["identity"] or r["created"]<a["started"]-1 or not all(
                m["identical"] for m in r["timings"]):
            raise ValueError("stale receipt")
        keyfile=home/"seeds.json"
        seeds=read(keyfile) if keyfile.exists() else {}
        for i,m in enumerate(r["timings"]):
            dest=root/f"pilot{i}" if a["job"]["stage"]=="pilot" else root
            if sha(dest/"fit"/"payload.json")!=m["sha256"] or sha(dest/"replay"/"payload.json")!=m["sha256"]:
                raise ValueError("altered payload")
            for k,v in read(dest/"fit"/"payload.json")["seeds"].items():
                if seeds.setdefault(k,v)!=v:
                    raise ValueError("seed collision")
        save(keyfile,seeds)
        protected=sum(m["verify_cpu"] for m in r["timings"])
        charged=max(r["cpu"],wall)
        a.update(state="verified",receipt_sha=sha(root/"complete.json"),measurements=r["timings"],
                 worker=r["pid"],cpu=r["cpu"],pools=r["pools"])
        ledger["finished"][name]=dict(a)
    except Exception as exc:
        a.update(state="interrupted" if code==75 or code==-1 else "failed",error=str(exc))
        if a["state"]=="failed":
            ledger["held"][a["job"]["family"]]=dict(id=name,error=str(exc))
    a["charged"]=charged
    ledger["used"]["science"]+=max(0.,charged-protected)
    ledger["used"]["protected"]+=protected
    save(home/"ledger.json",ledger)


def recover(home,bulk,ledger):
    for a in ledger["attempts"]:
        if a["state"] in ("starting","live"):
            if "pid" in a and alive(a["pid"],a["created"]):
                raise RuntimeError("live worker needs reconciliation")
            root=bulk/a["relative"]
            if (root/"identity.json").exists():
                peer=read(root/"identity.json")
                if alive(peer["pid"],peer["created"]):
                    raise RuntimeError("live scientific child")
            settle(home,bulk,ledger,a,0 if (root/"complete.json").exists() else -1)


def monitor(home,ledger,active,roster,state):
    ready=qualified(roster,ledger,active)
    rates=[estimate(j,ledger)[0] for j in ready]
    capacity=min(24.,max(0.,(START-time.time())/3600))*workers(home,2)
    target=min(3*capacity,(BUDGET["science"]-ledger["used"]["science"])/3600)
    save(home/"STATUS.json",dict(controller=os.getpid(),created=psutil.Process().create_time(),
        heartbeat=time.time(),state=state,gear=2,live=[dict(id=a["job"]["id"],pid=a["pid"],
            created=a["created"],started=a["started"]) for a in active],held=ledger["held"],
        finished=len(ledger["finished"]),registered=len(roster),ready=len(ready),
        next=[j["id"] for j in ready[:4]],used=ledger["used"],ready_hours=sum(rates)/3600,
        unmeasured=sum(v==0 for v in rates),target_hours=target,deficit=max(0.,target-sum(rates)/3600),
        remaining={k:BUDGET[k]-ledger["used"][k] for k in BUDGET},cutoff=START,park=PARK))


def dispatch(home,bulk,requested,advance):
    check_clock(home)
    if not (home/"checked.json").is_file() or read(home/"checked.json")["packet"]!=PACKET:
        raise ValueError("fixture receipt required")
    with owner(home/"owner.lock"):
        ledger=loads(home)
        if not ledger["setup"]:
            # Conservative single-slot bound for setup and development from receipt.
            ledger["setup"]=max(0,time.time()-T0)
            ledger["used"]["science"]+=ledger["setup"]
        bulk.mkdir(parents=True,exist_ok=True)
        save(bulk/"admission.json",dict(packet=PACKET,quota=LIMIT))
        validate(read(bulk/"admission.json"),dict(packet=PACKET,quota=LIMIT))
        recover(home,bulk,ledger)
        active={}
        last=0.
        while True:
            for worker in list(active):
                code=worker.poll()
                if code is not None:
                    settle(home,bulk,ledger,active.pop(worker),code)
                    last=0.
            registered=read(home/"armed.json")
            for family,token in registered.items():
                if ledger["registrations"].setdefault(family,token)!=token:
                    raise ValueError("registration replaced")
            roster=jobs(ledger["registrations"])
            if not advance:
                roster=[j for j in roster if j["rank"]==0]
            slots=workers(home,requested)
            reason="drained"
            while len(active)<slots:
                options=qualified(roster,ledger,list(active.values()))
                if not options:
                    break
                if time.time()>=START:
                    reason="cutoff"
                    break
                j=options[0]
                try:
                    reserved=admission(home,bulk,ledger,list(active.values()),j)
                    proc,rec=start(home,bulk,ledger,j,reserved)
                    active[proc]=rec
                    last=0.
                except (ValueError,OSError) as exc:
                    reason=str(exc)
                    break
            if not active:
                monitor(home,ledger,[],roster,reason if slots else "stopped")
                save(home/"ledger.json",ledger)
                break
            if time.time()-last>=20:
                monitor(home,ledger,list(active.values()),roster,"running")
                last=time.time()
            time.sleep(.5)


def child(root,token):
    from ghostscale.validation.soundingline.v36.shard import execute
    audit(BASE,token)
    job=read(root/"job.json")
    lease=read(root/"lease.json")
    if (job["design"]!=token or digest(encode(job))!=lease["identity"] or
        not alive(lease["controller"],lease["created"]) or time.time()>=lease["expires"]):
        raise ValueError("invalid worker lease")
    with owner(root/"exclusive.lock"):
        if (root/"complete.json").exists():
            raise ValueError("duplicate start")
        save(root/"identity.json",dict(pid=os.getpid(),created=psutil.Process().create_time()))
        try:
            execute(job,root)
        except InterruptedError:
            sys.exit(75)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--child",type=Path)
    p.add_argument("--token")
    p.add_argument("--fixture",choices=["all"])
    p.add_argument("--plan",action="store_true")
    p.add_argument("--check-clock",action="store_true")
    p.add_argument("--check-resume",action="store_true")
    p.add_argument("--register")
    p.add_argument("--workers",choices=["auto","1","2"])
    p.add_argument("--wave",type=int,choices=[1])
    p.add_argument("--continue-ready",action="store_true")
    args=p.parse_args()
    priority()
    if args.child:
        return child(args.child,args.token)
    home,bulk=paths()
    clock=check_clock(home)
    if args.fixture:
        from ghostscale.validation.soundingline.v36.fixtures import controls
        from ghostscale.validation.soundingline.v36.world import bridge
        from runners.check_v36 import exact
        result=controls()
        evidence=dict(packet=PACKET,controls=result,independent=exact(result),bridge=bridge(),grid=grid_hash_cached())
        save(home/"checked.json",evidence)
        print(encode(evidence).decode())
    elif args.plan:
        snapshot=loads(home)
        armed=read(home/"armed.json") if (home/"armed.json").exists() else {}
        for family,token in armed.items():
            audit(home/"capsules"/token,token)
            if digest(encode(inputs(family)))!=token:
                raise ValueError("input drift")
        if args.check_resume and snapshot["finished"]:
            sum(1 for _ in records(snapshot,bulk))
        ready=qualified(jobs(armed),snapshot,[a for a in snapshot["attempts"] if a["state"]=="live"])
        print(dict(clock=clock,armed=list(armed),external=bulk.is_dir(),remaining=len(ready),
                   next=[j["id"] for j in ready[:4]],grid=len(bank()),used=snapshot["used"],
                   controls=workers(home,2) if (home/"control.json").exists() else 0))
    elif args.register:
        if set(args.register)-set(FAMILIES) or not clock["open"]:
            raise ValueError("unknown or late registration")
        if not (home/"checked.json").exists():
            raise ValueError("missing fixture")
        armed=read(home/"armed.json") if (home/"armed.json").exists() else {}
        for f in args.register:
            token=capsule(home,f)
            if armed.setdefault(f,token)!=token:
                raise ValueError("frozen source")
        save(home/"armed.json",armed)
        save(home/"bank.json",bank())
        save(home/"manifest.json",jobs(armed))
        print(list(armed),len(jobs(armed)),grid_hash_cached())
    elif args.workers and args.wave:
        dispatch(home,bulk,1 if args.workers=="1" else 2,args.continue_ready)
    else:
        p.error("specify fixture, plan, register, or workers and wave")


if __name__=="__main__":
    main()
