"""Descriptive crossed estimates for checked V36 R3 and R4 blocks."""
from collections import Counter, defaultdict

from runners.run_v36 import BASE, paths, priority, workers, owner
from runners.audit_v36_late import COUNTS, labels
from runners.late_v36 import require, jobs
from runners.reserve_v36 import decompress
from runners.report_v36_reserve import crossed
from ghostscale.validation.soundingline.v36.protocol import (
    PACKET, TRANSFERS, digest, encode, read, save, sha)


def verified_sets(root,meta):
    public=read(BASE/"results/v36/SECOND_RESERVE_MANIFEST.json")
    require(meta["token"]==public["token"] and meta["registration"]==public["registration"]
            and meta["packet"]==PACKET and len(meta["excluded"])==12,"registration")
    require(Counter(x["group"] for x in meta["records"])==COUNTS,"membership")
    packs=defaultdict(list)
    for spec,receipt in zip(jobs(meta["token"],"primary"),meta["records"],strict=True):
        require(all(spec[k]==receipt[k] for k in ("id","group","rep","levels")),"receipt order")
        blob=decompress(root/(spec["id"]+".z"))
        require(receipt==blob["seal"] and receipt["block_sha"]==digest(encode(blob["blocks"])),
                "cache integrity")
        pack=packs[(spec["group"],tuple(spec["levels"]))]
        require(spec["rep"]==len(pack) and len(blob["blocks"])==32,"seed coverage")
        pack.append(blob["blocks"])
    return packs


def estimate(data,fields,group,comparisons):
    """Use identical paired draws across conditions. Keep raw endpoint means."""
    import numpy as np
    require(data.shape==(16,2,16,len(fields)) and np.isfinite(data).all(),"invalid panel")
    means=data.mean((0,2))
    out={t:dict(means=dict(zip(fields,means[i])),fits=16,blocks=16,worlds=800,paired=12800,
                contrasts={}) for i,t in enumerate(TRANSFERS)}
    for key,(a,b) in comparisons.items():
        pair=data[:,:,:,[fields.index(a),fields.index(b)]]
        stats=crossed(pair,"late-"+group)
        for t,s in stats.items():
            out[t]["contrasts"][key]={k:s[k] for k in ("candidate","rival","gain","ci95","fit95","block95")}
    if group=="G":
        for i,t in enumerate(TRANSFERS):
            x=data[:,i]
            mask=x[:,:,fields.index("help_headroom")]
            require(np.all((mask==0)|(mask==1)),"nonbinary help support")
            n=int(mask.sum())*50
            out[t].update(eligible_help=n,missing_help=12800-n)
            for k in ("help_time","neutral_help_time","help_censored"):
                out[t]["means"][k]=float((x[:,:,fields.index(k)]*mask).sum()/mask.sum()) if n else None
            if not n:
                out[t]["help_reason"]="no positive payoff gap"
    return out


def write_report(home):
    import numpy as np
    from ghostscale.validation.soundingline.v36.late_r3 import FIELDS
    from ghostscale.validation.soundingline.v36.late_r4 import F_FIELDS,G_FIELDS
    root=home/"verified-late"
    meta=read(root/"audit.json")
    packs=verified_sets(root,meta)
    tables=defaultdict(list)
    defs={
        "D":{"pin":("pin","pin_rival"),"free_bound":("pin","free_direct")},
        "E":{"forecast":("joint","direct"),"net_question":("priced_ask","without_ask"),
             "versus_risk":("priced_ask","risk_ask_cost"),"versus_optimistic":("priced_ask","optimistic_cost")},
        "G":{"prediction":("examples","neutral_examples"),"first_delivery":("delivery_cost","neutral_delivery_cost"),
             "regret":("regret_area","neutral_area"),"versus_scratch":("examples","scratch_examples")},
        "F":{"first_use":("evolve","rival"),"versus_private":("evolve","private"),
             "deletion":("evolve","deleted"),"versus_matched_deletion":("matched_row","deleted"),
             "after_practice":("adapted","evolve")}
    }
    d_fields=FIELDS[15:22]
    e_fields=FIELDS[:15]+FIELDS[22:]
    def append(family,levels,label,data,fields):
        tables[family].append(dict(levels=levels,condition=label,
            results=estimate(data,fields,family,defs[family])))
    for (group,levels),units in packs.items():
        kind=group[3]
        require(len(units)==16 and all(set(row)==labels(kind) for run in units for row in run),"grid")
        for label in sorted(labels(kind)):
            x=np.array([[row[label] for row in run] for run in units],float).reshape(16,2,16,-1)
            if kind=="D":
                if label=="q0.5-none":
                    append("D",levels,"shared",x[:,:,:,15:22],d_fields)
                append("E",levels,label,np.concatenate([x[:,:,:,:15],x[:,:,:,22:]],axis=-1),e_fields)
            else:
                append(kind,levels,label,x,F_FIELDS if kind=="F" else G_FIELDS)
    require({g:len(v) for g,v in tables.items()}=={"D":36,"E":324,"G":108,"F":216},"slice coverage")
    folder=BASE/"results/v36/second-reserve"
    folder.mkdir(exist_ok=True)
    save(folder/"RECEIPTS.json",meta)
    files={}
    for family,rows in tables.items():
        dest=folder/(family+".json")
        save(dest,dict(family=family,comparisons=defs[family],cells=rows))
        files[family]=dict(conditions=len(rows),file=dest.name,sha256=sha(dest))
    charges={g:dict(jobs=n,worker_cpu_seconds=sum(x["cpu"] for x in meta["records"] if x["group"]==g))
             for g,n in COUNTS.items()}
    save(folder/"INDEX.json",dict(packet=PACKET,registration=meta["registration"],token=meta["token"],
         receipt_sha=sha(folder/"RECEIPTS.json"),draws=2000,groups=charges,files=files,excluded=12,
         registered=720,total_slices=sum(map(len,tables.values())),status="descriptive",
         interpretation="Paired draws over fit seeds and blocks. D and E share jobs. No pooling of correlated settings."))
    snap=folder.parent/"CURRENT_STATUS.json"
    status=read(snap)
    status["second_reserve"]=dict(registered=720,verified=720,verified_utc=meta["verified_utc"],
        queue_state="drained",index="second-reserve/INDEX.json",captured_charges_through_reserve=meta["charges"],
        checked_on_gear=1)
    save(snap,status)
    print(charges,{g:len(v) for g,v in tables.items()})


if __name__=="__main__":
    priority()
    home,_=paths()
    with owner(home/"owner.lock"):
        require(workers(home,2)>=1,"no released slot")
        write_report(home)
