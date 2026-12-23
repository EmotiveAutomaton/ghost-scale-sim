"""This is a demonstration in a made world, not evidence about people."""
from contextlib import contextmanager
from datetime import datetime,timezone
from pathlib import Path
import os
import shutil
import time
import sys
import psutil
from .design import (ROOT,HOME,OLD,OUT,DOC,CAVEAT,EXACT,CORE,RESERVE,ORDER,PACKET,
                     build,require,read,sha,seal,encode)

FLOOR=30*2**30
PLAN=OUT/"MANIFEST.json"
LAYOUT=OUT/"LAYOUT.json"
PREVIOUS="aa7156fe217abb4c62d9ca7707b562385cb776829950952419af9ea379b05a53"
CHAIN=ROOT/"results/v37/plans/CONTINUATION.json"
BLOCKERS={"D3":"D","B2":"B","A4":"A3","H48":"H","Frenew":"F","Emix":"Erepair"}
THREADS=("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS",
         "NUMBA_NUM_THREADS","BLIS_NUM_THREADS","VECLIB_MAXIMUM_THREADS")
SCI=ROOT/"ghostscale/validation/soundingline"


def utc():
    return datetime.now(timezone.utc).isoformat()


def alive(pid,born):
    try:
        return abs(psutil.Process(pid).create_time()-born)<.01
    except psutil.NoSuchProcess:
        return False


def atomic(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_name(path.name+f".{os.getpid()}.part")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    for i in range(10):
        try:
            os.replace(tmp,path)
            break
        except PermissionError:
            if i==9:
                raise
            time.sleep(.025*2**min(i,6))


def save(path,obj):
    atomic(path,encode(obj)+b"\n")


def once(path,obj):
    if path.is_file():
        require(seal(read(path))==seal(obj),"immutable record "+path.name)
    else:
        save(path,obj)


def page(path,body):
    require(body.splitlines()[0]==CAVEAT,"missing warning")
    atomic(path,(body.rstrip()+"\n").encode())


@contextmanager
def exclusive(path,existing=False):
    if not existing:
        path.parent.mkdir(parents=True,exist_ok=True)
    # Never create or write the predecessor's lock. Release happens on handle close.
    with path.open("r+b" if existing else "a+b") as f:
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def shared(path):
    """Allow atomic rename while inspecting a live Windows heartbeat."""
    if os.name!="nt":
        return read(path)
    import ctypes
    import msvcrt
    import json
    from ctypes import wintypes
    create=ctypes.WinDLL("kernel32",use_last_error=True).CreateFileW
    create.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,
                     wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
    create.restype=wintypes.HANDLE
    handle=create(str(path),0x80000000,7,None,3,0,None)
    if handle==ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    fd=msvcrt.open_osfhandle(handle,os.O_RDONLY|os.O_BINARY)
    with os.fdopen(fd,"rb") as f:
        return json.load(f)


def blocked(state,expected,live):
    if state.get("registration")!=PREVIOUS:
        return "predecessor identity"
    if live or state.get("active") or state.get("readers") or state.get("ready"):
        return "V37 has live or ready work"
    if state.get("state")!="settled or held":
        return "no recorded release"
    statuses=state.get("states",{})
    if set(statuses)!=set(expected):
        return "incomplete predecessor ledger"
    for k,v in statuses.items():
        if v in ("verified","diagnose","INSTRUMENT FAILED"):
            continue
        if v=="pending" and statuses.get(BLOCKERS.get(k)) in ("diagnose","INSTRUMENT FAILED"):
            continue
        return f"V37 unresolved {k} {v}"
    return None


def predecessor():
    old=shared(OLD/"STATUS.json")
    who=old.get("controller")
    if not who or not old.get("created"):
        return "no predecessor identity",None
    if alive(who,old["created"]) or old.get("active"):
        return "V37 active",dict(controller=who,heartbeat=old.get("heartbeat"),
                                 active=sorted(old.get("active",{})))
    if (OLD/"STOP").exists() or (OLD/"follow/STOP").exists():
        return "predecessor operator hold",None
    prev=read(CHAIN)
    require(prev.pop("identity")==PREVIOUS==seal(prev),"predecessor plan")
    reason=blocked(old,prev["plans"],False)
    if reason:
        return reason,None
    for proc in psutil.process_iter(["name","cmdline"]):
        if "python" in (proc.info["name"] or "").lower():
            args=proc.info["cmdline"] or []
            if any(v.startswith("runners.") and "v37" in v for v in args):
                return "V37 process still active",None
    evidence={}
    for unit,value in old["states"].items():
        if value=="pending":
            continue
        path=OLD/"follow"/unit
        item=shared(path/"STATUS.json")
        if item.get("state")!=value or alive(item["pid"],item["created"]):
            return "pending exit "+unit,None
        stage=item["stage"]
        src=ROOT/"results/v37/continuation"/unit/(stage+".json")
        proof=read(path/stage/"settled.json")
        if proof["sha"]!=item["audit"] or item["id"]!=proof["id"] or sha(src)!=proof["sha"]:
            return "unbound predecessor "+unit,None
        evidence[unit]=dict(state=value,stage=stage,sha=proof["sha"])
    return None,dict(id=PREVIOUS,terminal=seal(old),stages=evidence)


def archive():
    policy=read(HOME.parent/"STORAGE_POLICY.json")
    require(policy["owner_authorized"],"archive authorization")
    return Path(policy["evidence_root"])/"runs"/"v38-20261222"


def resources(reserve=0):
    import threadpoolctl
    proc=psutil.Process()
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1" and
            all(os.environ.get(k)=="1" for k in THREADS) and
            all(lib["num_threads"]==1 for lib in threadpoolctl.threadpool_info()),"CPU contract")
    require(os.name!="nt" or proc.nice()==psutil.BELOW_NORMAL_PRIORITY_CLASS,"priority")
    require(not (HOME/"STOP").exists(),"operator hold")
    for path in (archive().parents[1],ROOT):
        require(shutil.disk_usage(path).free>=FLOOR+2*2**30+reserve,"disk floor")


def sources():
    paths=list((SCI/"v38").glob("*.py"))+list((ROOT/"runners").glob("*v38*.py"))
    paths+=list((ROOT/"tests").glob("test_v38*.py"))+[ROOT/"runners/bind_v36.py"]
    paths+=[DOC/p for p in ("PACKET.md","DESIGN_CHECK.md","README.md")]
    paths+=[SCI/"v36"/(m+".py") for m in ("world","common","protocol","__init__")]
    paths+=[SCI/"v37"/(m+".py") for m in ("f","mechanics","base","__init__")]
    paths+=[ROOT/p/"__init__.py" for p in ("ghostscale","ghostscale/validation",
             "ghostscale/validation/soundingline","runners") if (ROOT/p/"__init__.py").exists()]
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(paths)}


def validate(plan,root):
    token=plan["identity"]
    require(seal({k:v for k,v in plan.items() if k!="identity"})==token and
            plan["packet"]==PACKET and plan["predecessor"]==PREVIOUS,"registration")
    for path,expected in plan["sources"].items():
        require(sha(root/path)==expected,"changed source "+path)
    require(sha(root/LAYOUT.relative_to(ROOT))==plan["layout"],"grid")
    return token


def binding():
    plan=read(PLAN)
    token=validate(plan,ROOT)
    cap=HOME/"capsules"/token
    validate(plan,cap)
    require(read(HOME/"queue.json")["id"]==token and
            sha(PLAN)==sha(cap/PLAN.relative_to(ROOT)),"queue registration")
    return token


def register():
    require(not (HOME/"queue.json").exists(),"already registered")
    require(sha(DOC/"PACKET.md")==PACKET,"input")
    prior=read(CHAIN)
    require(prior.pop("identity")==PREVIOUS==seal(prior),"predecessor binding")
    start=time.process_time()
    grid=build()
    once(LAYOUT,grid)
    manifest=dict(caveat=CAVEAT,packet=PACKET,predecessor=PREVIOUS,
        version="V38",registered=utc(),exact=EXACT,primary=CORE,reserve=RESERVE,
        cpu_limit=None,closing_time=None,gpu=False,workers=2,threads=1,floor_gib=30,
        bootstrap=2000,layout=sha(LAYOUT),streams=grid["streams"],keys=grid["keys"],
        planned={k:{f:v[f] for f in ("pilot","primary","cells")} for k,v in grid["grids"].items()},
        sources=sources(),roster_cpu=time.process_time()-start)
    if PLAN.exists():
        prior=read(PLAN)
        validate(prior,ROOT)
        manifest={k:v for k,v in prior.items() if k!="identity"}
    token=seal(manifest)
    once(PLAN,dict(manifest,identity=token))
    cap=HOME/"capsules"/token
    for name in [*manifest["sources"],LAYOUT.relative_to(ROOT),PLAN.relative_to(ROOT)]:
        dest=cap/name
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(ROOT/name,dest)
    once(HOME/"queue.json",dict(id=token,after=PREVIOUS,units=EXACT+ORDER))
    print("V38 registered",binding(),grid["streams"],flush=True)
