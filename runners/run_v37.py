"""This is a demonstration in a made world, not evidence about people."""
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
import zlib

import psutil

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS",
            "NUMBA_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key]="1"
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
os.environ.pop("PYTHONPATH",None)
if os.name=="nt":
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)

from ghostscale.validation.soundingline.v37.base import (
    CAVEAT, DOC, FLOOR, HOME, KEYS, OUT, PACKET, ROOT, archive, authorize, digest,
    encode, read, require, save, sha, utc)
from ghostscale.validation.soundingline.v37 import calibrate as cal

SCI=Path("ghostscale/validation/soundingline/v37")
ORDER=("C1","E","G1","C2","G2")
DEPENDS={"C2":"C1","G2":"G1"}


@contextlib.contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+b") as f:
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def alive(pid,born):
    try:
        return abs(psutil.Process(pid).create_time()-born)<.01
    except psutil.NoSuchProcess:
        return False


def pins(family):
    paths=[SCI/(x+".py") for x in ("__init__","base","calibrate",family.lower())]
    paths.extend((Path("runners/run_v37.py"),DOC.relative_to(ROOT)/"DESIGN_CHECK.md",
                  DOC.relative_to(ROOT)/"PACKET.md",Path("results/v37/MANIFEST.json")))
    for name in ("runners","ghostscale","ghostscale/validation","ghostscale/validation/soundingline"):
        if (ROOT/name/"__init__.py").exists():
            paths.append(Path(name)/"__init__.py")
    return {p.as_posix():sha(ROOT/p) for p in paths}


def seal(spec):
    return digest(encode(spec))


def streams(wave,cell,rep):
    return {zlib.crc32(encode(["V37",*a])):encode(["V37",*a]) for a in cal.addresses(wave,cell,rep)}


def register(waves):
    authorize()
    root=archive()
    root.mkdir(parents=True,exist_ok=True)
    require(shutil.disk_usage(root).free>FLOOR+2**30,"archive")
    previous={}
    for f in sorted((HOME/"waves").glob("*/keys.json")):
        previous.update({int(k):v for k,v in read(f).items()})
    for w in waves:
        family=w[0]
        p=HOME/"waves"/w
        if (p/"seal.json").exists():
            require(seal(read(p/"spec.json"))==read(p/"seal.json")["id"],"prior seal")
            continue
        qual=read(OUT/(family+"_PILOTS.json"))
        prior=read(HOME/("pilot-"+family)/"plan.json")
        require(qual["passed"] and seal(prior)==qual["token"] and
                sha(ROOT/SCI/(family.lower()+".py"))==qual["pins"][0] and
                sha(ROOT/SCI/"base.py")==qual["pins"][2] and sha(DOC/"DESIGN_CHECK.md")==qual["pins"][3]
                and read(OUT/"EXACT.json")["result"]["checks"][family+"0"]["replay"],"qualification")
        cells=cal.roster(w,qual,prior)
        require(len({seal(c) for c,n in cells})==len(cells),"duplicate cell")
        keys={}
        for c,n in cells:
            for rep in range(n):
                cc=cal.configuration(w,c,rep)
                for k,b in streams(w,cc,rep).items():
                    require(k not in previous and k not in keys,"seed collision")
                    keys[k]=digest(b)
        require(len(keys)==2*sum(n for c,n in cells),"stream count")
        previous.update(keys)
        files=pins(family)
        keys={str(k):v for k,v in keys.items()}
        spec=dict(caveat=CAVEAT,packet=PACKET,wave=w,parent=DEPENDS.get(w),pins=files,
                  cells=cells,qualification=qual,registered=utc(),chunk=10 if family!="E" else 20,
                  keys=seal(keys),panels=sum(n for c,n in cells),replay=True)
        token=seal(spec)
        cap=HOME/"capsules"/token
        for rel,h in files.items():
            dest=cap/rel
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/rel,dest)
            require(sha(dest)==h,"source copy")
        save(p/"keys.json",keys)
        save(p/"spec.json",spec)
        save(OUT/"plans"/(w+".json"),dict(spec,identity=token))
        save(p/"seal.json",dict(id=token))
        print(w,token,spec["panels"],"panels",len(keys),"keys",flush=True)


def check(spec,token,root):
    require(seal(spec)==token and spec["packet"]==PACKET,"binding")
    require(all(sha(root/k)==v for k,v in spec["pins"].items()),"frozen source")


def freeze(path,rows):
    tmp=path.with_suffix(".part")
    with tmp.open("wb") as f:
        f.write(zlib.compress(encode(rows),3))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


def unpack(path):
    import json
    return json.loads(zlib.decompress(path.read_bytes()))


def resolve(folder,token,cell_id,start,stop):
    receipt=read(folder/"complete.json")
    require([receipt[k] for k in ("id","cell","start","stop")]==[token,cell_id,start,stop]
            and receipt["original"]==sha(folder/"original.z")==sha(folder/"replay.z")
            and receipt["threads"]==1 and not receipt["device"],"receipt or replay")
    data=unpack(folder/"original.z")
    require(len(data)==stop-start and [a["rep"] for a in data]==list(range(start,stop))
            and all(a["cell"]==cell_id and a["id"]==token for a in data),"denominator")
    return receipt,data


def execute(folder,spec,token,index,cell,start,stop,fn,control):
    import threadpoolctl
    w=spec["wave"]
    cpu,wall=time.process_time(),time.perf_counter()
    def evaluate(rep):
        require(not (control/"STOP").exists(),"operator stop")
        cfg=cal.configuration(w,cell,rep)
        KEYS.clear()
        value=fn(cfg,w.lower()+"-locked",rep)
        require(KEYS==streams(w,cfg,rep),"undocumented random stream")
        return dict(id=token,cell=index,rep=rep,result=value)
    for side in ("original","replay"):
        rows=[evaluate(rep) for rep in range(start,stop)]
        freeze(folder/(side+".z"),rows)
    original=sha(folder/"original.z")
    require(original==sha(folder/"replay.z"),"replay failed")
    decisions=[cal.summarize(w,cal.configuration(w,cell,r["rep"]),r["result"],
                             spec["qualification"],r["rep"]) for r in unpack(folder/"original.z")]
    pools=threadpoolctl.threadpool_info()
    require(pools and all(p["num_threads"]==1 for p in pools) and
            os.environ["CUDA_VISIBLE_DEVICES"]=="-1","worker pools")
    if os.name=="nt":
        require(psutil.Process().nice()==psutil.BELOW_NORMAL_PRIORITY_CLASS,"priority")
    save(folder/"complete.json",dict(id=token,cell=index,start=start,stop=stop,
        original=original,decisions=seal(decisions),cpu=time.process_time()-cpu,
        elapsed=time.perf_counter()-wall,threads=1,device=False,ended=utc()))


def run_wave(p,bulk,token):
    spec=read(p/"spec.json")
    check(spec,token,ROOT)
    require(read(p/"seal.json")["id"]==token,"wrong wave")
    w=spec["wave"]
    fn=importlib.import_module("ghostscale.validation.soundingline.v37."+w[0].lower()).panel
    control=p.parents[1]
    home=bulk/w/token
    proc=psutil.Process()
    state=dict(wave=w,id=token,started=utc(),pid=proc.pid,created=proc.create_time(),complete=0,
               total=spec["panels"],cpu=0.,elapsed=0.,state="running",heartbeat=utc())
    save(p/"STATUS.json",state)
    tables=[]
    receipts=[]
    for i,(cell,n) in enumerate(spec["cells"]):
        decisions=[]
        for start in range(0,n,spec["chunk"]):
            require(not (control/"STOP").exists() and not (p/"STOP").exists(),"operator stop")
            require(min(shutil.disk_usage(bulk).free,shutil.disk_usage(p).free)>FLOOR+2**30,"storage")
            stop=min(start+spec["chunk"],n)
            folder=home/f"{i:04d}-{start:03d}"
            done=list(folder.glob("*/complete.json"))
            require(len(done)<=1,"duplicate completion")
            if done:
                dest=done[0].parent
            else:
                dest=folder/f"try-{len(list(folder.glob('try-*'))):03d}"
                dest.mkdir(parents=True)
                save(dest/"identity.json",dict(pid=proc.pid,created=proc.create_time(),id=token,
                     cell=i,start=start,stop=stop,started=utc()))
                cpu=time.process_time()
                try:
                    execute(dest,spec,token,i,cell,start,stop,fn,control)
                except BaseException as error:
                    save(dest/"failed.json",dict(error=str(error),cpu=time.process_time()-cpu,ended=utc()))
                    raise
            r,records=resolve(dest,token,i,start,stop)
            calls=[cal.summarize(w,cal.configuration(w,cell,row["rep"]),row["result"],
                                 spec["qualification"],row["rep"]) for row in records]
            require(seal(calls)==r["decisions"],"call drift")
            decisions.extend(calls)
            receipts.append(dict(key=dest.relative_to(home).as_posix(),sha=sha(dest/"complete.json")))
            state.update(complete=state["complete"]+len(records),heartbeat=utc(),cpu=state["cpu"]+r["cpu"],
                         elapsed=state["elapsed"]+r["elapsed"],last=receipts[-1])
            save(p/"STATUS.json",state)
        require(len(decisions)==n,"cell count")
        tables.append(dict(cell=cell,n=n,counts=cal.tally(decisions)))
        save(p/"cells"/f"{i:04d}.json",tables[-1])
    ruling=cal.gates(w,tables)
    save(p/"audit.json",dict(id=token,tables=tables,receipts=receipts,gates=ruling))
    state.update(state="verified" if ruling["passed"] else "diagnose",audit=sha(p/"audit.json"),heartbeat=utc())
    save(p/"STATUS.json",state)


def status(p):
    return read(p/"STATUS.json") if (p/"STATUS.json").exists() else {}


def eligible(w):
    p=HOME/"waves"/w
    if not (p/"seal.json").exists() or (p/"STOP").exists():
        return False
    if w in DEPENDS:
        q=HOME/"waves"/DEPENDS[w]
        state=status(q)
        if state.get("state")!="verified" or state["audit"]!=sha(q/"audit.json"):
            return False
    state=status(p)
    return state.get("state") not in ("verified","diagnose","fault") and not (
        state.get("pid") and alive(state["pid"],state["created"]))


def dispatch():
    active={}
    me=psutil.Process()
    with exclusive(HOME/"owner.lock"):
        while True:
            for w,proc in list(active.items()):
                if proc.poll() is not None:
                    p=HOME/"waves"/w
                    state=status(p)
                    if proc.returncode or state.get("state") not in ("verified","diagnose"):
                        save(p/"STATUS.json",dict(state,state="fault",code=proc.returncode,heartbeat=utc()))
                    del active[w]
            ctrl=read(HOME/"control.json")
            require(ctrl["workers"] in (1,2,3,4) and ctrl["threads"]==1 and not ctrl["gpu"],"live contract")
            ready=[w for w in ORDER if w not in active and eligible(w)]
            if not (HOME/"STOP").exists():
                while ready and len(active)<ctrl["workers"]:
                    authorize()
                    w=ready.pop(0)
                    p=HOME/"waves"/w
                    token=read(p/"seal.json")["id"]
                    cap=HOME/"capsules"/token
                    spec=read(p/"spec.json")
                    check(spec,token,cap)
                    require(seal(read(p/"keys.json"))==spec["keys"],"stream drift")
                    with (p/"worker.log").open("ab") as sink:
                        active[w]=subprocess.Popen([sys.executable,"-B","-m","runners.run_v37",
                          "--child",str(p),str(archive()),token],cwd=cap,stdout=sink,stderr=sink,
                          creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            save(HOME/"STATUS.json",dict(controller=me.pid,created=me.create_time(),heartbeat=utc(),
                 active={k:v.pid for k,v in active.items()},ready=ready,workers=ctrl["workers"],
                 state="running" if active else "registered waves settled or held"))
            if not active:
                break
            time.sleep(4)


def main():
    parser=argparse.ArgumentParser()
    p=parser.add_mutually_exclusive_group(required=True)
    p.add_argument("--register",nargs="+",choices=ORDER)
    p.add_argument("--child",nargs=3)
    p.add_argument("--run",action="store_true")
    p.add_argument("--plan",action="store_true")
    a=parser.parse_args()
    if a.child:
        folder,bulk,token=a.child
        with exclusive(Path(folder)/"worker.lock"):
            run_wave(Path(folder),Path(bulk),token)
    elif a.register:
        with exclusive(HOME/"registration.lock"):
            register(a.register)
    elif a.plan:
        authorize()
        print({w:eligible(w) for w in ORDER},shutil.disk_usage(archive()).free)
    else:
        dispatch()


if __name__=="__main__":
    main()
