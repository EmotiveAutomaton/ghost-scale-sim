"""Independent, read-only landing audit for the V36 second reserve."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from itertools import product
import math
import sqlite3
import time
import zlib

from runners.run_v36 import BASE, loads, owner, paths, priority, workers
from runners.late_v36 import registration, jobs, parent_job, load_parents, require
from runners.reserve_v36 import compress, decompress
from ghostscale.validation.soundingline.v36.protocol import (
    PACKET, START, PARK, TRANSFERS, BUDGET, digest, encode, read, save, sha)
from ghostscale.validation.soundingline.v36.bank import GRIDS

COUNTS={"R3-DE":576,"R4-G":48,"R4-F-small":48,"R4-F-expanded":48}


def labels(family):
    if family=="D":
        return {f"q{q}-{law}" for q,law in product(GRIDS["R3"]["reliability"],GRIDS["R3"]["refusal"])}
    g=GRIDS["R4"]
    return {f"{t}-w{w}-q{q}" for t,w,q in product(g["target"],g["weight"],g["audience"])}


def control(job,key,x,baseline):
    kind=job["family"]
    require(len(x)=={"D":25,"G":24,"F":18}[kind] and all(map(math.isfinite,x)),"endpoint schema")
    if kind=="D":
        pins,_,hold=job["levels"]
        active=min(hold,8) if pins else 0
        require(x[:4]==baseline[:4] and x[9:]==baseline[9:] and x[0]==x[3],"offer affected prior")
        require(x[22]==0 and 0<=x[8]<=x[7]<=x[9]==12,"permission or quota")
        require(x[19]==active/8 and x[20]==x[21]==8-active,"pin duration or restoration")
        if key.startswith("q0.5-"):
            require(x[3]==x[4] and x[7]==0,"independent answer")
        if key.endswith("-none"):
            require(x[8]==0,"unregistered refusal")
    if kind=="G":
        require(x[:15]==baseline[:15] and x[17]==baseline[17] and x[23]==baseline[23],
                "audience affected prediction")
        require(0<=x[0]<=256 and 0<=x[1]<=256 and 0<=x[9]<=1 and 0<=x[10]<=1,"crossing")
        if key.endswith("-w0-q0.5"):
            require(x[15]==x[16]==x[18]==x[22]==0 and x[19]==x[20]==256,"empty payoff")
    if kind=="F":
        require(x[0]==x[11],"population reinstatement")


def verify_row(job,row,identity,layout,block):
    n=job["n"]
    require((row["identity"],row["transfer"],row["block"],row["n"])==
            (identity,layout,block,n),"block binding")
    means=row["means"]
    expected=labels(job["family"])
    require(set(means)==expected and set(row["traces"])==(expected if block==0 else set()),"grid or trace")
    for key,m in means.items():
        ref="q0.5-none" if job["family"]=="D" else key.split("-")[0]+"-w0-q0.5"
        control(job,key,m,means[ref])
        if block==0:
            for xs,mean in zip(row["traces"][key],m,strict=True):
                require(len(xs)==n and math.isclose(math.fsum(xs)/n,mean,abs_tol=1e-10,rel_tol=1e-12),
                        "independent trace sum")
    return means


def check(job,bulk,root,streams,entry=None):
    name=job["id"]
    ident=digest(encode(job))
    require(read(root/"job.json")==job,name+" job")
    f=root/"complete.json"
    proof=read(f)
    m=proof["timing"]
    require(proof["identity"]==ident and m["pools"] and set(m["pools"])=={1}
            and m["device_seconds"]==0,name+" identity or pools")
    if entry:
        lease=read(root/"lease.json")
        actual=read(root/"identity.json")
        require(lease["bound"]==entry["bound"]==ident and lease["deadline"]==PARK and
                sha(f)==entry["receipt"] and entry["state"]=="verified",name+" ledger")
        require(proof["pid"]==actual["pid"] and proof["created"]==actual["created"]
                and entry["start"]-1<=proof["created"]<=entry["end"]<=PARK
                and entry["start"]<START and entry["protected"]==m["verify"]
                and entry["charged"]+entry["protected"]>=m["cpu"],name+" time")
    parents=load_parents(job,bulk)
    fit=root/"fit"
    replay=root/"replay"
    require(sha(fit/"panel.z")==sha(replay/"panel.z")==m["sha"],name+" replay")
    panel=decompress(fit/"panel.z")
    require(panel["identity"]==ident and panel["model"]==m["model"],name+" model binding")
    for d in (fit,replay):
        frozen=read(d/"frozen.json")
        require(frozen["identity"]==ident and frozen["model_sha"]==m["model"]==
                digest(encode(frozen["model"])),name+" frozen weights")
        if job["family"]=="D":
            require(frozen["model"]==parents,name+" inherited readers")
    for k,v in panel["seeds"].items():
        require(int(k)==zlib.crc32(v.encode()) and streams.get(int(k))==v,name+" indexed stream")
    target=list(product(TRANSFERS,range(job["blocks"])))
    require(m["worlds"]==len(target)*job["n"] and m["slices"]==len(labels(job["family"])),name+" sample")
    data=[verify_row(job,row,ident,tr,b) for row,(tr,b) in zip(panel["rows"],target,strict=True)]
    seal=dict(id=name,group=job["group"],levels=job["levels"],rep=job["rep"],bound=ident,receipt=sha(f),
              sha=m["sha"],model=m["model"],worlds=m["worlds"],slices=m["slices"],
              cpu=m["cpu"],block_sha=digest(encode(data)))
    if entry:
        seal.update(charged=entry["charged"],protected=entry["protected"])
    return dict(seal=seal,blocks=data),m


def audit_all(home,bulk):
    start=time.time()
    reg=registration(home)
    p=home/"late"
    token=reg["token"]
    public=read(BASE/"results/v36/SECOND_RESERVE_MANIFEST.json")
    require(public["registration"]==digest(encode(reg)) and public["ordered_jobs_sha256"]==digest(encode(reg["jobs"]))
            and public["token"]==token and public["excluded_pilots"]==reg["pilots"],"qualification")
    state=read(p/"STATUS.json")
    require(state["state"]=="drained" and not state["held"] and not state["active"] and state["token"]==token
            and state["finished"]==state["registered"]==720,"not settled")
    db=sqlite3.connect((p/"ledger.sqlite").as_uri()+"?mode=ro",uri=True)
    db.row_factory=sqlite3.Row
    try:
        require(db.execute("PRAGMA quick_check").fetchone()[0]=="ok","ledger integrity")
        attempts=[dict(x) for x in db.execute("SELECT * FROM attempts ORDER BY start")]
        streams=dict(db.execute("SELECT id,key FROM streams"))
    finally:
        db.close()
    done={x["id"]:x for x in attempts if x["state"]=="verified"}
    expected={j["id"] for j in reg["jobs"]}
    require(set(done)==expected and len(done)==sum(x["state"]=="verified" for x in attempts)==720
            and all(x["id"] in expected and x["end"] for x in attempts),"missing or duplicate attempt")
    require(all(x["end"]<=y["start"] for x,y in zip(attempts,attempts[1:])),"overlapping jobs")
    for k,c in (("science","charged"),("protected","protected")):
        used=reg["used"][k]+math.fsum(x[c] for x in attempts)
        require(math.isclose(state["used"][k],used,abs_tol=1e-6) and used<=BUDGET[k],"charge")
    prior=loads(home)
    folder=bulk/"late"/token
    dest=home/"verified-late"
    dest.mkdir(exist_ok=True)
    pilots=[]
    for spec in jobs(token,"pilot"):
        j=parent_job(spec,prior)
        item,m=check(j,bulk,folder/j["id"],streams)
        require(m==reg["pilots"][j["group"]][j["rep"]],"pilot timing")
        pilots.append(item["seal"])
    require(len(pilots)==12,"excluded sample")
    print("12 excluded measurements matched",flush=True)
    records=[]
    for j in reg["jobs"]:
        name=j["id"]
        item,_=check(j,bulk,folder/name,streams,done[name])
        compress(dest/(name+".z"),item)
        records.append(item["seal"])
        if len(records)%120==0:
            print(len(records),"verified",flush=True)
    require(Counter(x["group"] for x in records)==COUNTS,"group counts")
    meta=dict(token=token,packet=PACKET,registration=public["registration"],attempts=Counter(x["state"] for x in attempts),
              excluded=pilots,transfers=TRANSFERS,charges=state["used"],records=records,
              verified_utc=datetime.now(timezone.utc).isoformat(),audit_seconds=time.time()-start)
    save(dest/"audit.json",meta)
    print("Verified",COUNTS,"in",round(meta["audit_seconds"],2),"seconds")


if __name__=="__main__":
    priority()
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",required=True,action="store_true")
    parser.parse_args()
    home,bulk=paths()
    with owner(home/"owner.lock"):
        require(workers(home,2)>=1,"no released slot")
        audit_all(home,bulk)
