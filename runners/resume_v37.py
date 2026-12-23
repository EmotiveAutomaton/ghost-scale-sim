"""This is a demonstration in a made world, not evidence about people."""
import argparse
import os
import subprocess
import sys
import time
import psutil

from runners import continue_v37 as m, run_v37 as q
from ghostscale.validation.soundingline.v37.base import (
    DOC, HOME, OUT, ROOT, archive, read, require, save, sha, utc)

LOCAL=m.LOCAL
RECOVERY=LOCAL/"recovery/A2"
REPORT=OUT/"CONTINUATION_IO.json"
PIN=ROOT/"runners/resume_v37.py"
OWNER=78308
BORN=1797951187.73624


def stable(path,data,writer=save):
    for n in range(10):
        try:
            writer(path,data)
            return
        except PermissionError as error:
            if n==9 or getattr(error,"winerror",None) not in (5,32,33,None):
                raise
            time.sleep(.025*2**min(6,n))


def verify_prefix():
    evidence=read(RECOVERY/"audit.json")
    require(evidence["verified_pairs"]==31 and evidence["recorded"]==30 and
            sha(RECOVERY/"STATUS.json")==evidence["before"] and
            sha(RECOVERY/"STATUS.json.74568.part")==evidence["pending"],"write history")
    token=evidence["admission"]
    bulk=archive()/"continuation"/"A2"/"pilot"/token
    receipts=[]
    charge=0.
    for i in range(31):
        path,=(bulk/f"00000-{i:03d}").glob("*/complete.json")
        r,rows=q.resolve(path.parent,token,0,i,i+1)
        charge+=r["cpu"]
        receipts.append(sha(path))
    require(q.seal(receipts)==evidence["receipts"] and charge==evidence["cpu"] and
            sha(LOCAL/"A2"/"pilot"/"admission.json")==sha(RECOVERY/"admission.json"),"A2 prefix")
    return evidence


def check():
    spec,token=m.binding()
    history=read(REPORT)
    require(history["parent"]==token and history["adapter"]==sha(PIN) and
            history["protocol"]==sha(DOC/"CONTINUATION_IO.md"),"I/O binding")
    return token


def register():
    spec,token=m.binding()
    record=verify_prefix()
    require(record["parent"]==token and not REPORT.exists(),"register once")
    stable(REPORT,dict(record,adapter=sha(PIN),protocol=sha(DOC/"CONTINUATION_IO.md"),
                       registered=utc(),action="Resume after status replacement error without changing science."))


def handover(check_id):
    """Wait only for the old owner to reach a worker boundary."""
    control=LOCAL/"STOP"
    msg="I/O handover "+sha(REPORT)
    while q.alive(OWNER,BORN):
        require(not (HOME/"STOP").exists() and not control.exists(),"operator stop")
        current=q.status(HOME)
        require(current["controller"]==OWNER and current["registration"]==check_id,"owner changed")
        # Do not contend with the scientific worker over its status file.
        children=[]
        for pid in current["active"].values():
            try:
                child=psutil.Process(pid)
                require(child.ppid()==OWNER,"launcher ownership")
                children.append(child)
            except psutil.NoSuchProcess:
                pass
        if children:
            psutil.wait_procs(children,timeout=30)
            continue
        if any("runners.continue_v37" in (child.cmdline() or [])
               for child in psutil.Process(OWNER).children()):
            time.sleep(1)
            continue
        with control.open("x",encoding="utf-8") as f:
            f.write(msg)
        try:
            psutil.Process(OWNER).wait()
        except psutil.NoSuchProcess:
            pass
        require(control.read_text(encoding="utf-8")==msg,"external stop")
        control.rename(RECOVERY/"handover.marker")
        break


def dispatch(token):
    me=psutil.Process()
    with q.exclusive(HOME/"owner.lock"), q.exclusive(HOME/"build.lock"):
        before=q.status(HOME)
        require(not q.alive(before["controller"],before["created"]) and not before["active"],
                "prior process still present")
        require(not any(q.eligible(k) for k in q.ORDER),"earlier queue")
        verify_prefix()
        active={}
        states={}
        for k in m.p.UNITS:
            state=q.status(LOCAL/k)
            require(not state.get("pid") or not q.alive(state["pid"],state["created"]),"live worker")
            states[k]=state.get("state","pending")
        if states["A2"]=="fault":
            require(sha(LOCAL/"A2/STATUS.json")==read(REPORT)["before"],"changed failure")
            states["A2"]="resume"
        require(not (LOCAL/"STOP").exists(),"operator stop")
        stable(RECOVERY/"previous-owner.json",before)
        stable(HOME/"STATUS.json",dict(controller=me.pid,created=me.create_time(),registration=token,
                                     active={},state="starting",heartbeat=utc()))
        while True:
            for k,child in list(active.items()):
                if child.poll() is not None:
                    path=LOCAL/k
                    status=q.status(path)
                    if child.returncode or status.get("state") not in m.FINAL:
                        status.update(unit=k,state="fault",code=child.returncode,heartbeat=utc())
                        stable(path/"STATUS.json",status)
                    states[k]=status["state"]
                    del active[k]
            work=m.ready(active,states,lambda k:m.dependency(k).is_file())
            ctrl=read(HOME/"control.json")
            require(ctrl["threads"]==1 and not ctrl["gpu"] and 1<=ctrl["workers"]<=4,"resource policy")
            readers=m.audits()
            slots=max(0,min(2,ctrl["workers"])-len(readers))
            stopped=(HOME/"STOP").exists() or (LOCAL/"STOP").exists()
            while work and not stopped and len(active)<slots:
                m.capacity()
                k=work.pop(0)
                with (LOCAL/k/"worker.log").open("ab") as log:
                    active[k]=subprocess.Popen([sys.executable,"-B","-m","runners.resume_v37","--unit",k],
                        cwd=ROOT,stdout=log,stderr=log,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                states[k]="running"
            running=bool(active or (not stopped and (work or readers)))
            state=dict(controller=me.pid,created=me.create_time(),registration=token,
                adapter=sha(REPORT),heartbeat=utc(),workers=slots,active={k:v.pid for k,v in active.items()},
                ready=work,states=states,readers=sorted(readers),state="running" if running else "settled or held")
            stable(LOCAL/"STATUS.json",state)
            stable(HOME/"STATUS.json",state)
            if not running:
                break
            time.sleep(6)


def main():
    cli=argparse.ArgumentParser()
    cmd=cli.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--handover",action="store_true")
    cmd.add_argument("--unit",choices=m.p.UNITS)
    args=cli.parse_args()
    m.capacity()
    if args.handover:
        with q.exclusive(LOCAL/"io.lock"):
            if not REPORT.exists():
                register()
            check_id=check()
            print("Validated continuation. Waiting for the previous worker boundary.",flush=True)
            handover(check_id)
            print("Controller handover",utc(),flush=True)
            dispatch(check_id)
    else:
        token=check()
        owner=q.status(HOME)
        require(owner["registration"]==token and q.alive(owner["controller"],owner["created"]) and
                owner["controller"] in [v.pid for v in psutil.Process().parents()],"owner required")
        # Limit the adapter to this worker's receipt writer. The scientific code stays sealed.
        m.save=stable
        m.worker(args.unit)


if __name__=="__main__":
    main()
