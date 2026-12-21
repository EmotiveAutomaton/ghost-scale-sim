"""This is a demonstration in a made world, not evidence about people."""
import argparse
import importlib
import os
import time

from runners.run_v36 import owner, priority
from ghostscale.validation.soundingline.v37.base import (
    DOC, HOME, KEYS, OUT, PACKET, ROOT, archive, authorize, digest, encode,
    read, record, require, save, sha, utc)


def cases(family, module):
    if family == "E":
        for world in module.WORLDS:
            yield dict(world=world,writers=1000,incidents=5000,median=6,half=6,
                       mirror=0 if world=="variable" else .3,size=0 if world in module.WORLDS[:3] else .5)
    else:
        yield from module.pilots()


def paired(module,cell,split,rep,folder,token):
    start,cpu=time.perf_counter(),time.process_time()
    identity=digest(encode([token,cell,split,rep]))
    path=folder/identity
    if (path/"receipt.json").exists():
        r=read(path/"receipt.json")
        require(r["identity"]==identity and sha(path/"original.json")==sha(path/"replay.json")==r["sha"],
                "changed receipt")
        return r
    dest=path
    for name in ("original","replay"):
        KEYS.clear()
        output=module.panel(cell,split,rep)
        save(dest/(name+".json"),dict(id=identity,result=output,streams={str(k):v.decode() for k,v in KEYS.items()}))
        del output
    h=sha(dest/"original.json")
    require(h==sha(dest/"replay.json"),"pilot replay difference")
    receipt=dict(identity=identity,sha=h,seconds=time.perf_counter()-start,
                 cpu=time.process_time()-cpu,bytes=sum(p.stat().st_size for p in path.glob("*.json")))
    save(dest/"receipt.json",receipt)
    return receipt


def run(family):
    mod=importlib.import_module("ghostscale.validation.soundingline.v37."+family.lower())
    files=[mod.__file__,__file__,str(ROOT/"ghostscale/validation/soundingline/v37/base.py"),
           str(DOC/"DESIGN_CHECK.md")]
    pins=[sha(f) for f in files]
    controls=mod.exact()
    require(encode(controls)==encode(mod.exact()),"fixture replay")
    roster=list(cases(family,mod))
    spec=dict(family=family,pins=pins,packet=PACKET,check=controls,cells=roster,count=40,split="pilot")
    token=digest(encode(spec))
    local=HOME/("pilot-"+family)
    folder=archive()/"pilot"/family/token
    local.mkdir(parents=True,exist_ok=True)
    if (local/"plan.json").exists():
        require(digest(encode(read(local/"plan.json")))==token,"pilot identity changed")
    else:
        save(local/"plan.json",spec)
        for i,file in enumerate(files):
            (local/(str(i)+".source")).write_bytes(open(file,"rb").read())
    receipts=[]
    start=utc()
    for rep in range(40):
        for i,cell in enumerate(roster):
            authorize()
            require([sha(f) for f in files]==pins,"pilot source drift")
            r=paired(mod,cell,"pilot",rep,folder,token)
            receipts.append(r)
            state=dict(owner=os.getpid(),stage="excluded",token=token,started=start,heartbeat=utc(),
                       finished=len(receipts),registered=40*len(roster),sample=r)
            save(local/"STATUS.json",state)
            if rep==0 and i==0:
                save(local/"timing.json",r)
                print("timed excluded pair",r,flush=True)
    state.update(stage="verified",cpu=sum(r["cpu"] for r in receipts),receipts=digest(encode(receipts)))
    save(local/"receipts.json",receipts)
    save(local/"STATUS.json",state)
    print(state,flush=True)


if __name__=="__main__":
    priority()
    parser=argparse.ArgumentParser()
    parser.add_argument("family",choices=["C","E","G"])
    args=parser.parse_args()
    with owner(HOME/("pilot-"+args.family+".lock")):
        run(args.family)
