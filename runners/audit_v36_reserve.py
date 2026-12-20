"""Reconcile every frozen reserve job with both runs and the independent traces.

This is a read-only consumer of the run store. A compact local cache of verified
block means separates the slow evidence read from deterministic report creation.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import math
import sqlite3
import time

from runners.run_v36 import audit, loads, paths, priority, workers, owner
from runners.reserve_v36 import sources, roster, reconstruct, decompress, compress
from ghostscale.validation.soundingline.v36.bank import grid_hash
from ghostscale.validation.soundingline.v36.protocol import (
    PACKET, TRANSFERS, encode, digest, read, save, sha)


def require(value, reason):
    if not value:
        raise ValueError(reason)


def expected_job(job, ledger):
    if job["bank"] == "R6":
        return dict(job, parent=None)
    key=f'{job["family"]}-core-{job["stage"]}-{job["rep"]:02d}'
    entry=ledger["finished"][key]
    return dict(job,parent=dict(relative=entry["relative"],
                                sha=[m["sha256"] for m in entry["measurements"]]))


def check(job,root,entry,ledger):
    name=job["id"]
    bound=digest(encode(job))
    require(entry["bound"]==bound and entry["state"]=="verified",name+" ledger")
    require(sha(root/"complete.json")==entry["receipt"],name+" receipt")
    require(read(root/"job.json")==job,name+" spec")
    proof=read(root/"complete.json")
    require(proof["identity"]==bound and len(proof["times"])==1,name+" identity")
    measured=proof["times"][0]
    result=reconstruct(job,root)
    require(all(measured[k]==v for k,v in result.items()),name+" reconstructed evidence")
    if job["parent"]:
        ref=ledger["finished"][f'{job["family"]}-core-primary-{job["rep"]:02d}']
        require(ref["measurements"][0]["model_sha"]==result["model"],name+" inherited weights")
    payload=decompress(root/"fit/panel.z")
    rows=payload["rows"]
    require(len(rows)==2*job["blocks"] and result["worlds"]==1600,name+" sample")
    for row in rows:
        require(row["identity"]==bound and row["n"]==50,name+" block")
        require(all(math.isfinite(v) for values in row["means"].values() for v in values),name+" means")
        if job["bank"]=="R6":
            for rot in (0,1):
                require(row["means"][f"rotation{rot}-intact"]==row["means"][f"rotation{rot}-restore"],
                        name+" restoration")
    data=[r["means"] for r in rows]
    seal=dict(id=name,group=job["group"],levels=job["levels"],rep=job["rep"],bound=bound,
              receipt=entry["receipt"],block_sha=digest(encode(data)),cpu=measured["cpu"],
              charged=entry["charge"]+entry["protected"],**result)
    return dict(seal=seal,blocks=data)


def audit_all(home,bulk):
    start=time.time()
    reg=read(home/"reserve.json")
    token=reg["token"]
    require(reg["packet"]==PACKET and reg["grid"]==grid_hash(),"registration")
    require(token==digest(encode(sources())),"reserve source drift")
    audit(home/"capsules"/token,token)
    require(reg["jobs"]==list(roster(token,"primary")),"bank membership")
    ledger=loads(home)
    folder=bulk/"reserve"/token
    dest=home/"verified-reserve"
    dest.mkdir(exist_ok=True)
    db=sqlite3.connect((home/"reserve.sqlite").as_uri()+"?mode=ro",uri=True)
    db.row_factory=sqlite3.Row
    try:
        require(db.execute("PRAGMA quick_check").fetchone()[0]=="ok","ledger integrity")
        attempts=[dict(row) for row in db.execute("SELECT * FROM attempts")]
    finally:
        db.close()
    verified={r["id"]:r for r in attempts if r["state"]=="verified"}
    require(len(verified)==len(reg["jobs"])==sum(r["state"]=="verified" for r in attempts)==1536,
            "missing or duplicate reserve attempts")
    samples=0
    for j in roster(token,"pilot"):
        j=expected_job(j,ledger)
        root=folder/j["id"]
        proof=read(root/"complete.json")
        require(read(root/"job.json")==j and proof["identity"]==digest(encode(j)),"pilot identity")
        require(proof["times"]==reg["pilots"][j["group"]] and len(proof["times"])==3,"pilot receipt")
        for i,m in enumerate(proof["times"]):
            checked=reconstruct(dict(j,rep=i),root/f"measurement{i}")
            require(all(m[k]==v for k,v in checked.items()),"pilot replay")
            samples+=1
    print(samples,"excluded reserve measurements rechecked",flush=True)
    manifests=[]
    for j in reg["jobs"]:
        job=expected_job(j,ledger)
        name=job["id"]
        row=check(job,folder/name,verified[name],ledger)
        compress(dest/(name+".z"),row)
        manifests.append(row["seal"])
        if len(manifests)%128==0:
            print(len(manifests),"verified",flush=True)
    meta=dict(token=token,packet=PACKET,attempts=Counter(r["state"] for r in attempts),
              pilots=samples,measured_jobs=len(manifests),transfers=TRANSFERS,
              charges=read(home/"RESERVE_STATUS.json")["used"],
              records=manifests,verified_utc=datetime.now(timezone.utc).isoformat(),
              audit_seconds=time.time()-start)
    save(dest/"audit.json",meta)
    print("reconciled",len(manifests),"jobs",Counter(r["group"] for r in manifests),flush=True)


if __name__=="__main__":
    priority()
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",required=True,action="store_true")
    parser.parse_args()
    home,bulk=paths()
    with owner(home/"owner.lock"):
        require(workers(home,2)==1,"a single released Gear 1 slot is required")
        audit_all(home,bulk)
