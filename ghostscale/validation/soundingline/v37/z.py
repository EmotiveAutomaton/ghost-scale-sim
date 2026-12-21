"""This is a demonstration in a made world, not evidence about people."""
import math
import time
import numpy as np

from .base import ROOT, HOME, OUT, TRANSFERS, authorize, digest, encode, read, record, require, save, sha
from ..v36.protocol import BUDGET, START, PARK, LIMIT, rng
from ..v36.anonymous import ARMS
from runners import direction_v36 as old
from runners.direction_v36_worker import models


def reconcile(reg, ledger, state, pilots_end):
    require(state["state"] == "drained" and not state["live"] and not state["held"]
            and not ledger["held"] and state["registered"] == state["finished"] == 96
            and state["excluded"] == 18 and state["gear"] == 2
            and state["registration"] == digest(encode(reg)), "incomplete study")
    require(len(ledger["finished"]) == 114 and ledger["primary_start"] >= pilots_end, "coverage")
    usage = reg["initial_used"].copy()
    usage["science"] += ledger["primary_start"] - pilots_end
    events = []
    for a in ledger["attempts"]:
        require(a["state"] in ("verified", "interrupted") and reg["created"] <= a["started"] < START
                and a["started"] <= a["ended"] <= PARK, "attempt timing")
        events.extend([(a["started"], 1), (a["ended"], -1)])
        check = sum(m["verify_cpu"] for m in a.get("measurements", []))
        require(a["charged"] == max(a["wall"], a.get("cpu", 0)) and 0 <= check <= a["charged"], "cost")
        usage["science"] += a["charged"] - check
        usage["protected"] += check
    live = 0
    for _, change in sorted(events):
        live += change
        require(0 <= live <= 2, "concurrency")
    for k in BUDGET:
        require(abs(usage[k] - ledger["used"][k]) < 1e-6 and usage[k] <= BUDGET[k], "charge drift")
    size = reg["prior_bytes"] + sum(a.get("bytes", 0) for a in ledger["attempts"])
    require(state["bytes"] == size < LIMIT and state["used"] == ledger["used"], "footprint")


def inspect_one(j, a, root, bulk, streams):
    from ghostscale.validation.soundingline.v36 import anonymous as op
    identity = digest(encode(j))
    receipt = read(root/"complete.json")
    lease = read(root/"lease.json")
    ident = read(root/"identity.json")
    require(a["job"] == j and a["exit"] == 0 and a["state"] == "verified" and
            a["identity"] == identity == lease["identity"] == receipt["identity"]
            and a["started"] == lease["started"] and lease["started"] < START
            and lease["expires"] == PARK, "lease")
    require(receipt["pid"] == ident["pid"] == a["worker"] and receipt["created"] == ident["created"]
            and a["started"]-1 <= ident["created"] <= a["ended"] and set(receipt["pools"]) == {1}
            and receipt["cpu"] == a["cpu"] and receipt["timings"] == a["measurements"], "worker")
    m, = a["measurements"]
    require(m["identical"] and m["device_seconds"] == 0, "hardware or replay")
    q = read(root/"fit/payload.json")
    require(all(streams.get(k) == v for k,v in q["seeds"].items()), "seed outside manifest")
    data = models(j, bulk)
    if data:
        require(op.develop(j["group"], data, j["development"], j["dev_n"]) == j["alignment"],
                "development decision")
    rows=[]
    for r in q["rows"]:
        mask=np.array(r["count"])>0
        means={}
        for name,cols in r["trace"].items():
            vals=np.array([math.fsum(x)/j["n"] for x in cols])
            require(np.max(abs(vals-r["means"][name]))<1e-10 and cols[0]==cols[2],"trace sums")
            require(np.array_equal(mask*np.asarray(cols[1]),cols[4]) and
                    np.all(np.asarray(cols[3])[~mask]==0),"exposure")
            means[name]=[*vals,float(np.asarray(cols[0])[mask].sum()/j["n"])]
        rows.append(dict(mask="".join("1" if k else "0" for k in mask), means=means,
                         possible=sum(r["geometric"]),directions=sum(r["count"])))
    decision=j["alignment"]
    return dict(id=j["id"],group=j["group"],rep=j["rep"],stage=j["stage"],identity=identity,
                receipt=a["receipt_sha"],payload=m["sha256"],worker_cpu=m["cpu"],
                selected_matched=any(v==decision["selected"] for u,v in decision["pairs"]),
                parent=j["prior"],rows=rows)


def verify():
    home,bulk=old.native.paths()
    p=home/"direction"
    reg,ledger,target=old.registration(home,p,bulk,deep=True)
    status=read(p/"STATUS.json")
    reconcile(reg,ledger,status,read(p/"pilots_complete.json")["at"])
    manifest=read(old.ROOT/"DIRECTION_MANIFEST.json")
    pilots=old.qualification(reg,ledger)
    require(pilots==read(p/"qualified.json") and all(manifest[k]==v for k,v in pilots.items())
            and digest(encode(reg["jobs"]))==manifest["job_roster_sha256"],"roster")
    streams=old.reserve_streams(home)
    require(digest(encode(streams))==reg["seed_digest"]==manifest["seed_digest"],"streams")
    records=[]
    for j in reg["jobs"]:
        a=ledger["finished"][j["id"]]
        records.append(inspect_one(j,a,target/a["relative"],bulk,streams))
    require(len({r["payload"] for r in records})==114,"duplicate")
    pins=[dict(id=j["id"],decision=digest(encode(j["alignment"])),parent_job=j["prior"],
               parents=[p["model"] for p in j["parents"]]) for j in reg["jobs"] if j["stage"]=="primary"]
    require(pins==manifest["alignment_pins"],"selection")
    return dict(registration=status["registration"],manifest=sha(old.ROOT/"DIRECTION_MANIFEST.json"),
                historical_used=ledger["used"],attempts=len(ledger["attempts"]),
                records=records,finished=status["heartbeat"])


def draws():
    g=rng("F","direction1","both","paired-bootstrap",0)
    return g.multinomial(16,np.full(16,1/16),size=(2,2000))/16


def ratio(n,d,weights):
    f,b=weights
    def div(a,c):
        return np.divide(a,c,out=np.full_like(a,np.nan),where=c>0)
    def full(v):
        return np.einsum("di,itj,dj->dt",f,v,b,optimize=True)
    point=div(n.sum((0,2)),d.sum((0,2)))
    boot=div(full(n),full(d))
    fit=div(f@n.sum(2),f@d.sum(2))
    block=div(b@n.sum(0).T,b@d.sum(0).T)
    width=np.quantile(np.max(abs(boot-point),1),.95) if np.isfinite(boot).all() else None
    out={}
    for i,t in enumerate(TRANSFERS):
        ci=lambda v:np.quantile(v[:,i],[.025,.975]) if np.isfinite(v[:,i]).all() else None
        out[t]=dict(value=point[i] if np.isfinite(point[i]) else None,ci=ci(boot),fit=ci(fit),
                    block=ci(block),empty=int(np.isnan(boot[:,i]).sum()),
                    simultaneous=None if width is None else [point[i]-width,point[i]+width])
    return out


def report(cache):
    weights=draws()
    results={}
    overlaps={}
    masks={}
    for group in ARMS:
        rr=[r for r in cache["records"] if r["stage"]=="primary" and r["group"]==group]
        require([r["rep"] for r in rr]==list(range(16)),"missing fit")
        rows=[row for r in rr for row in r["rows"]]
        mask=np.array([[c=="1" for c in row["mask"]] for row in rows]).reshape(16,2,16,50)
        masks[group]=mask
        den=mask.mean(3)
        data={k:np.array([r["means"][k] for r in rows]).reshape(16,2,16,6) for k in rows[0]["means"]}
        net={k:v[...,4]-v[...,3] for k,v in data.items()}
        if group.startswith("B"):
            for length in ("episode","first"):
                for part in ("joint","sensor","motor"):
                    net[f"{part}_added_{length}"]=net[f"{part}_partner_{length}"]-net[f"{part}_private_{length}"]
                for env in ("private","partner","added"):
                    net[f"interaction_{env}_{length}"]=(net[f"joint_{env}_{length}"]-
                            net[f"motor_{env}_{length}"]-net[f"sensor_{env}_{length}"])
        estimates={k:ratio(v,den,weights) for k,v in net.items()}
        for k,v in data.items():
            for i,t in enumerate(TRANSFERS):
                z=v[:,i].mean((0,1))
                p=den[:,i].mean()
                estimates[k][t].update(intact=z[0],deletion=z[1],rescue=z[2],
                       ordinary_damage=z[1]-z[0],supported=[z[c]/p for c in (5,4,3)] if p else None)
        results[group]=dict(estimates=estimates,eligible=mask.sum((0,2,3)),per_fit=mask.sum((2,3)),
                            selected_matched=sum(x["selected_matched"] for x in rr),
                            cpu_seconds=sum(x["worker_cpu"] for x in rr))
        print(group,results[group]["eligible"],[(k,[round(r[t]["value"],5) if r[t]["value"] is not None
             else None for t in TRANSFERS]) for k,r in estimates.items() if k in ("ordinary","joint_added_episode")])
    for left,right in zip(ARMS[::2],ARMS[1::2]):
        overlaps[left.split("-")[0]]=(masks[left]&masks[right]).sum((0,2,3))
    return dict(groups=results,overlaps=overlaps,transfers=TRANSFERS,
                order=["intact","deleted","restored","control_supported","deleted_supported","intact_supported"])


if __name__=="__main__":
    authorize()
    wall,cpu=time.perf_counter(),time.process_time()
    cache=verify()
    save(HOME/"z-audit.json",cache)
    summary=report(cache)
    primary=[r for r in cache["records"] if r["stage"]=="primary"]
    for g in ARMS:
        save(OUT/"Z"/(g+".json"),[r for r in primary if r["group"]==g])
    proofs=[{k:v for k,v in r.items() if k!="rows"} for r in cache["records"]]
    record("Z1",dict(**summary,proofs=proofs,archive={k:v for k,v in cache.items() if k!="records"},
           evidence={g:sha(OUT/"Z"/(g+".json")) for g in ARMS}),wall,cpu)
