"""Independent receipt, sample and identity checks for the V36 precision landing."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import time
import zlib

from ghostscale.validation.soundingline.v36.protocol import (
    BUDGET, LIMIT, PACKET, START, PARK, TRANSFERS, digest, encode, read, save, sha)
from runners.check_v36 import verify_files
from runners.precision_v36 import (
    ORDER, RESULT, VARIANT, account, registration, require, seed_preview, verify_pilots)
from runners import run_v36 as native


def reconcile(reg, ledger, state, ended_pilots):
    require(state["state"]=="drained" and not state["held"] and not state["live"]
            and not ledger["held"] and state["finished"]==state["registered"]==128
            and state["pilots"]==4 and state["gear"]==2,"unfinished precision queue")
    attempts=ledger["attempts"]
    require(len(ledger["finished"])==132 and state["registration"]==digest(encode(reg)),"roster")
    events=[]
    used=reg["initial_used"].copy()
    require(ledger["primary_start"]>=ended_pilots,"pilot clock")
    used["science"]+=ledger["primary_start"]-ended_pilots
    for a in attempts:
        require(a["state"] in ("verified","interrupted") and reg["created"]<=a["started"]<START
                and a["started"]<=a["ended"]<=PARK,"attempt timing")
        events.extend([(a["started"],1),(a["ended"],-1)])
        verification=sum(m["verify_cpu"] for m in a.get("measurements",[]))
        require(a["charged"]==max(a["wall"],a.get("cpu",0)) and 0<=verification<=a["charged"],"cost")
        used["science"]+=a["charged"]-verification
        used["protected"]+=verification
    active=0
    for _,change in sorted(events):
        active+=change
        require(0<=active<=2,"concurrency")
    for k in BUDGET:
        require(abs(used[k]-ledger["used"][k])<1e-6 and used[k]<=BUDGET[k],"charge drift")
    require(state["used"]==ledger["used"] and account(reg,ledger)==state["bytes"]<LIMIT,"account")


def controls(family,row,model):
    t=row["trace"]
    if family=="B":
        for env,arm in (("e1","candidate"),("e2","rival")):
            require(t[env+"rescue"]==t[env+"k8"],"B restoration")
            require(all(abs(x-y-v)<1e-10 for x,y,v in zip(t[env+"refit"],t[env+"k8"],t[arm],strict=True)),
                    "B removal contrast")
    elif family=="F":
        require(model["rival"] in ("fixed","neural","local","search") and
                t["restore"]==t["candidate"]==t["evolve"] and t["rival"]==t[model["rival"]],"F restoration")
    elif family=="G":
        for arm,other in (("evade","candidate"),("neutral","rival"),("scratch","scratch")):
            require(t[arm]==t[other] and all(n in (0,1,2,4,8,16,32,64,128,256) and (not c or n==256)
                    for n,c in zip(t[arm],t[arm+"_censored"],strict=True)),"G censoring")
    elif family=="I":
        require(all(t["free"]) and not any(t["none_free"]) and set(t["twin"])=={.5},"I free choice or twin")
        require(len(model["shuffle_gain"])==200 and model["exchangeable_pairs"]==128 and
                sum(x>.005 for x in model["shuffle_gain"])==model["margin_crossings"],"I calibration")
    else:
        raise ValueError("unknown family")


def verify_one(job,entry,root,streams):
    key=job["id"]
    bound=digest(encode(job))
    proof=read(root/"complete.json")
    lease=read(root/"lease.json")
    ident=read(root/"identity.json")
    pilot=job["stage"]=="pilot"
    require(entry["state"]=="verified" and entry["exit"]==0 and entry["job"]==read(root/"job.json")==job
            and entry["identity"]==proof["identity"]==lease["identity"]==bound
            and sha(root/"complete.json")==entry["receipt_sha"],key+" receipt")
    require(proof["created"]==ident["created"] and proof["pid"]==ident["pid"]==entry["worker"]
            and entry["started"]-1<=proof["created"]<=entry["ended"] and lease["expires"]==PARK
            and proof["cpu"]==entry["cpu"] and set(proof["pools"])=={1},key+" worker")
    require(proof["timings"]==entry["measurements"] and len(proof["timings"])==(3 if pilot else 1),
            key+" exposure")
    items=[]
    for i,m in enumerate(proof["timings"]):
        j=dict(job,rep=i,variant=VARIANT+f"-excluded{i}") if pilot else job
        path=root/f"pilot{i}" if pilot else root
        checked=verify_files(path,digest(encode(j)))
        require(all(checked[k]==m[k] for k in checked) and m["device_seconds"]==0
                and m["n"]==(80 if pilot else 1600),key+" replay")
        data=read(path/"fit/payload.json")
        f=j["family"]
        require(all(data[k]==j[k] for k in ("family","variant","stage","rep")),key+" split")
        for k,v in data["seeds"].items():
            parts=json.loads(v)
            require(streams.get(k)==v and zlib.crc32(v.encode())==int(k) and
                    parts[:3]==["V36",f,j["stage"]+":"+j["variant"]],key+" stream")
        model=data["model"]
        if f=="F":
            require(model["schedule"]==([16,8,8] if pilot else [64,32,32]),"F schedule")
        extras={}
        if f=="F":
            extras["rival"]=model["rival"]
        if f=="I":
            extras={k:model[k] for k in ("planted","margin_crossings","calibration_tail","exchangeable_pairs")}
        rows=[]
        for row in data["rows"]:
            controls(f,row,model)
            require(all(math.isfinite(v) for v in row["means"].values()),key+" invalid metric")
            rows.append(row["means"])
        items.append(dict(id=key,family=f,stage=j["stage"],rep=j["rep"],model=m["model_sha"],
                          payload=m["sha256"],identity=m["identity"],receipt=entry["receipt_sha"],
                          cpu=m["cpu"],verification_cpu=m["verify_cpu"],n=m["n"],extras=extras,
                          means_sha=digest(encode(rows)),rows=rows))
    return items


def verify(home,bulk):
    tick=time.perf_counter()
    p=home/"precision"
    reg,ledger,target=registration(home,p,bulk)
    status=read(p/"STATUS.json")
    reconcile(reg,ledger,status,read(p/"pilots_complete.json")["at"])
    manifest=read(RESULT/"PRECISION_MANIFEST.json")
    receipt=verify_pilots(p,reg,ledger)
    require(read(p/"qualified.json")==receipt and all(manifest[k]==v for k,v in receipt.items())
            and manifest["job_roster_sha256"]==digest(encode(reg["jobs"]))
            and manifest["binding"]==reg["binding"],"public bindings")
    streams=seed_preview(home)
    require(digest(encode(streams))==manifest["seed_digest"]==reg["seed_digest"],"seed inventory")
    records=[]
    for job in reg["jobs"]:
        a=ledger["finished"][job["id"]]
        require(a["relative"]==job["id"]+f'/try-{a["attempt"]:02d}',"attempt directory")
        records.extend(verify_one(job,a,target/a["relative"],streams))
    require(Counter((x["stage"],x["family"]) for x in records)==
            {(s,f):n for s,n in (("pilot",3),("primary",32)) for f in ORDER},"incomplete family")
    require(len({x["identity"] for x in records})==len({x["payload"] for x in records})==140,"duplicate")
    stats=dict(registered=128,pilots=12,attempts=Counter(a["state"] for a in ledger["attempts"]),
               used=ledger["used"],bytes=status["bytes"],packet=PACKET,registration=manifest["registration"],
               transfers=TRANSFERS,ended_utc=datetime.fromtimestamp(status["heartbeat"],timezone.utc).isoformat(),
               verified_utc=datetime.now(timezone.utc).isoformat(),audit_seconds=time.perf_counter()-tick)
    cache=p/"checked.json"
    save(cache,dict(stats=stats,records=records))
    save(p/"checked.sha.json",dict(sha=sha(cache)))
    print(stats,flush=True)


if __name__=="__main__":
    native.priority()
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",required=True,action="store_true")
    parser.parse_args()
    home,bulk=native.paths()
    with native.owner(home/"owner.lock"):
        require(native.workers(home,2)>0,"no released CPU slot")
        verify(home,bulk)
