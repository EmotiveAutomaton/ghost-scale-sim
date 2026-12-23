"""This is a demonstration in a made world, not evidence about people."""
import argparse
import os
import sys
import time
from datetime import datetime
import subprocess
import psutil
from ghostscale.validation.soundingline.v38 import design as d, runtime as rt
from ghostscale.validation.soundingline.v38.design import (require,read,sha,seal,HOME,OUT,OLD,
                                                         EXACT,ORDER,CORE,SPECIAL)

STATUS=HOME/"STATUS.json"
SELF=psutil.Process()
STATES=("DESCRIPTIVE ONLY","INSTRUMENT FAILED")
HELD={"M2":"M1","M3":"M1","R2":"R1","R3":"R1"}


def configure():
    for name in rt.THREADS:
        os.environ[name]="1"
    os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    if os.name=="nt":
        SELF.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)


def publish(token,state,**details):
    rt.save(STATUS,dict(plan=token,controller=SELF.pid,created=SELF.create_time(),
                        heartbeat=rt.utc(),state=state,**details))


def worker(slot,nonce):
    initial=rt.shared(STATUS)
    job=initial["job"]
    require(initial["state"]=="running" and initial["controller"] in
            [v.pid for v in SELF.parents()] and initial["nonce"]==nonce and
            initial["plan"]==job["token"]==rt.binding() and slot in (0,1),"supervised worker")
    controller=initial["controller"]
    birth=initial["created"]
    with rt.exclusive(HOME/f"slot-{slot}.lock"):
        from ghostscale.validation.soundingline.v38 import engine
        started=time.perf_counter()
        stamp=0
        def pulse(layout,stage,j,state,force=False):
            nonlocal stamp
            now=time.perf_counter()
            if force or now-stamp>=15:
                require(rt.alive(controller,birth) and rt.shared(STATUS).get("nonce")==nonce,
                        "owner unavailable")
                rt.resources()
                stamp=now
                rt.save(HOME/f"worker-{slot}.json",dict(pid=SELF.pid,created=SELF.create_time(),
                    heartbeat=rt.utc(),job=job,slot=slot,layout=layout["index"],index=j,state=state))
        engine.run_shard(job,slot,pulse)
        rt.once(HOME/"runs"/nonce/f"{slot}.json",dict(plan=job["token"],job=seal(job),
            pid=SELF.pid,created=SELF.create_time(),cpu=time.process_time(),
            seconds=time.perf_counter()-started,slot=slot,finished=rt.utc()))


def launch(job):
    token=job["token"]
    require(token==rt.binding(),"launch identity")
    rt.resources()
    nonce=os.urandom(12).hex()
    publish(token,"running",job=job,nonce=nonce,active={})
    children={}
    try:
        for slot in range(2):
            args=[sys.executable,"-B","-m","runners.run_v38","--worker",str(slot),nonce]
            flags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0
            with (HOME/f"worker-{slot}.log").open("ab") as stream:
                children[slot]=subprocess.Popen(args,stdout=stream,stderr=subprocess.STDOUT,
                                                creationflags=flags,cwd=d.ROOT)
        while True:
            live={i:c.pid for i,c in children.items() if c.poll() is None}
            if not live:
                break
            publish(token,"running",job=job,nonce=nonce,active=live)
            time.sleep(5)
    finally:
        # A peer fault never interrupts a live writer.
        for proc in children.values():
            proc.wait()
    require(all(c.returncode==0 for c in children.values()),"worker fault, keep all evidence")
    workers=[read(HOME/"runs"/nonce/f"{slot}.json") for slot in children]
    require(all(w["plan"]==token and w["job"]==seal(job) and w["slot"]==i
                for i,w in enumerate(workers)),"worker receipts")
    publish(token,"verified workers",job=job,active={})
    return workers


def certified(path,token):
    signature=HOME/"verified"/path.relative_to(OUT)
    if not path.is_file():
        require(not signature.exists(),"missing signed stage")
        return None
    data=read(path)
    require(data["plan"]==token,"stage plan")
    if not signature.exists():
        # An interrupted publication must still be rechecked against the cell audits.
        return None
    require(read(signature)==dict(plan=token,digest=sha(path)),"stage digest")
    return data


def certify(path,token):
    rt.once(HOME/"verified"/path.relative_to(OUT),dict(plan=token,digest=sha(path)))
    return certified(path,token)


def timing(token,unit,a):
    from ghostscale.validation.soundingline.v38 import engine as e
    grid=e.grid_for(unit)
    def heartbeat(layout,stage,j,state):
        publish(token,"timing",unit=unit,attempt=a,part=state,active={0:SELF.pid})
    return e.timed(token,e.layout_list(grid,a)[0],grid,heartbeat)


def phase(token,unit,a,split,cutoff,prior):
    from ghostscale.validation.soundingline.v38 import engine as e
    path=e.file_for(unit,a,split)
    prev=certified(path,token)
    if prev:
        require(prev["prior"]==prior and prev["cutoff"]==cutoff,"previous stage")
        return prev
    control_path=path.with_name("controls.json")
    checks={}
    if split=="primary" and unit=="R1":
        publish(token,"controls",unit=unit,active={0:SELF.pid})
        checks=e.reference(unit,a)
        rt.once(control_path,dict(plan=token,controls=checks))
    job=dict(token=token,unit=unit,attempt=a,cutoff=cutoff,split=split)
    workers=[]
    for stage in (split,"audit"):
        workers.extend(launch(dict(job,stage=stage)))
    require(rt.binding()==token,"source changed")
    if path.exists():
        # Salvage a completely written stage only if its entire deterministic content agrees.
        workers=read(path)["workers"]
    e.stage_summary(token,unit,a,split,cutoff,checks,workers,prior)
    return certify(path,token)


def exact(token,unit):
    from ghostscale.validation.soundingline.v38 import engine as e
    path=OUT/(unit+".json")
    publish(token,"exact",unit=unit,active={0:SELF.pid})
    fn=e.MODELS[unit[0]].exact
    one,two=fn(),fn()
    require(seal(one)==seal(two),"exact replay")
    rt.once(path,dict(plan=token,unit=unit,checks=one,replay=seal(two),verified=True))
    certify(path,token)
    return dict(unit=unit,state="landed",warrant=STATES[0],result=sha(path),exact=True)


def complete(token,unit,item):
    path=OUT/unit/"FINAL.json"
    rt.once(path,dict(plan=token,unit=unit,state="landed",**item))
    return certify(path,token)


def ordinary(token,unit,book):
    from ghostscale.validation.soundingline.v38 import engine as e, returns
    parent=HELD.get(unit)
    if parent and book[parent]["warrant"]==STATES[1]:
        return complete(token,unit,dict(warrant=STATES[1],held_by=parent,executed=False))
    for a in (0,1):
        forecast=timing(token,unit,a)
        returns.status(token,book,unit,"pilot",a)
        pilot=phase(token,unit,a,"pilot",None,seal(forecast))
        cutoff=None
        if unit=="S2":
            routine,=[x for x in pilot["cells"] if not x["cell"]["reversal"]]
            cutoff=routine["threshold"]
            require(cutoff>0,"pilot cutoff")
        returns.status(token,book,unit,"primary",a)
        primary=phase(token,unit,a,"primary",cutoff,sha(e.file_for(unit,a,"pilot")))
        gate=primary["gate"]
        if gate["passed"]:
            break
        returns.diagnose(unit,a,gate)
    return complete(token,unit,dict(warrant=STATES[int(not gate["passed"])],
                        attempt=a,executed=True,result=sha(e.file_for(unit,a,"primary")),
                        checks=len(gate["checks"]),failures=len(gate["failures"])))


def second_module(token,book):
    from ghostscale.validation.soundingline.v38 import engine as e
    tables={}
    for unit in ("P1","M1"):
        a=book[unit]["attempt"]
        grid=e.grid_for(unit)
        path=OUT/SPECIAL/(unit+".json")
        data=certified(path,token)
        if not data:
            workers=launch(dict(token=token,unit=unit,attempt=a,stage="matrix"))
            rows=[read(e.special_path(layout)) for layout in e.layout_list(grid,a)]
            primary=read(e.file_for(unit,a,"primary"))
            require([r["source"] for r in rows]==primary["proofs"] and
                    all(r["n"]==40 and max(r["discrepancies"])==r["maximum"] for r in rows),
                    "frozen solver sources")
            if path.is_file():
                workers=read(path)["workers"]
            rt.once(path,dict(plan=token,unit=unit,workers=workers,cells=rows))
            data=certify(path,token)
        tables[unit]=dict(result=sha(path),count=40*len(data["cells"]),
                          maximum=max(r["maximum"] for r in data["cells"]))
    fail=sum(x["maximum"]>1e-6 for x in tables.values())
    return complete(token,SPECIAL,dict(warrant=STATES[int(fail>0)],executed=True,
                                        parity=tables,checks=2,failures=fail))


def active(token,release):
    from ghostscale.validation.soundingline.v38 import returns
    rt.resources()
    require(rt.binding()==token,"activation")
    t0=OUT/"T0.json"
    if not t0.exists():
        rt.once(t0,dict(plan=token,utc=rt.utc(),release=release))
    require(read(t0)["plan"]==token,"T0 identity")
    book={}
    for unit in EXACT:
        book[unit]=exact(token,unit)
        returns.status(token,book)
    opening={u:timing(token,u,0) for u in ("P1","P2")}
    returns.open_leaf(token,book,opening)
    for unit in ORDER:
        rt.resources()
        prior=certified(OUT/unit/"FINAL.json",token)
        if not prior:
            returns.status(token,book,unit,"matrix" if unit==SPECIAL else "pilot")
            prior=second_module(token,book) if unit==SPECIAL else ordinary(token,unit,book)
        book[unit]=prior
        returns.file_family(token,book,unit)
        returns.status(token,book)
    require(rt.binding()==token and tuple(book)==EXACT+ORDER,"terminal coverage")
    returns.close(token,book)
    publish(token,"empty",active={},closed=read(OUT/"CLOSE.json"))


def wait(token):
    with rt.exclusive(HOME/"waiter.lock"):
        try:
            if STATUS.exists():
                last=rt.shared(STATUS)
                require(last.get("plan")==token,"different owner registration")
                if last.get("state")=="fault":
                    now=rt.utc()
                    seconds=(datetime.fromisoformat(now)-datetime.fromisoformat(last["heartbeat"])).total_seconds()
                    record=HOME/"faults"/(seal(last)+".json")
                    if not record.exists():
                        rt.once(record,dict(fault=last,resumed=now,seconds=max(0.,seconds)))
                if last.get("state")=="empty":
                    close=read(OUT/"VERIFY.json")
                    require(close["plan"]==token and close["leaf"]==sha(d.LEAF/"02-close/manifest.json")
                            and close["theory"]==sha(d.DOC/"THEORY_RETURN.md"),"closure changed")
                    return
            while True:
                if (HOME/"STOP").exists():
                    publish(token,"operator hold",active={})
                    return
                try:
                    reason,release=rt.predecessor()
                except (OSError,KeyError,ValueError,psutil.Error) as err:
                    reason,release="unverified predecessor "+str(err),None
                if reason:
                    publish(token,"queued",reason=reason,predecessor=release,active={})
                    time.sleep(30)
                    continue
                # An orphan from a previous controller must exit before any new admission.
                if any("runners.run_v38" in (p.info["cmdline"] or [])
                       and "--worker" in p.info["cmdline"]
                       for p in psutil.process_iter(["cmdline"])):
                    publish(token,"queued",reason="waiting for V38 worker exit",active={})
                    time.sleep(15)
                    continue
                # Only after an evidenced, inactive, terminal predecessor. Never write its lock.
                with rt.exclusive(OLD/"owner.lock",existing=True),rt.exclusive(HOME/"owner.lock"):
                    reason,release=rt.predecessor()
                    if not reason:
                        publish(token,"admitted",active={})
                        active(token,release)
                        return
        except Exception as err:
            publish(token,"fault",error=str(err),active={})
            raise


def main():
    configure()
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    for flag in ("register","status","wait"):
        group.add_argument("--"+flag,action="store_true")
    group.add_argument("--worker",nargs=2)
    args=parser.parse_args()
    require(d.ROOT==d.ROOT.cwd(),"run at repository root")
    if args.register:
        from ghostscale.validation.soundingline.v38 import returns
        with rt.exclusive(HOME/"register.lock"):
            rt.register()
            returns.status(rt.binding(),{},waiting=True)
    elif args.status:
        print(rt.binding(),rt.shared(STATUS) if STATUS.exists() else "registered",flush=True)
    elif args.worker:
        worker(int(args.worker[0]),args.worker[1])
    else:
        wait(rt.binding())


if __name__=="__main__":
    main()
