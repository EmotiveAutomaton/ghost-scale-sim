"""Crossed descriptive estimates for verified V36 reserve blocks."""
from collections import defaultdict,Counter
import argparse
from runners.run_v36 import BASE,paths,priority
from runners.reserve_v36 import decompress,roster
from runners.audit_v36_reserve import require
from ghostscale.validation.soundingline.v36.protocol import (
    PACKET,read,save,sha,digest,encode,rng,TRANSFERS)

FIELDS={
    "R1-A":["joint","development_rival","lookup"],
    "R1-B":["refit_minus_full_env1","refit_minus_full_env2","smooth_minus_full_env2"],
    "R2-C":["negative_selective_return","negative_context_return","pre","post",
            "last40_old","shortcut_use","ever_discovered","paid_price"],
    "R5-H":["vector_failure","scalar_failure","limited_failure"],
    "R5-I":["inspection_loss_on_free","base_loss_on_free","free","inspection_loss_all","base_loss_all"],
    "R6-A":["joint","development_rival"]+sorted(["joint4","joint8","joint16","dense","heads","lookup","affine","full"]),
    "R6-B":["refit_minus_full_env1","refit_minus_full_env2"]+sorted(
        [f"e{e}k{k}" for e in (1,2) for k in (1,2,4,7,8,16,32)]
        +[f"e{e}{arm}" for e in (1,2) for arm in ("dense","heads")])
}


def crossed(array, group, support=False):
    """Fit, transfer, held block, endpoint. Never treat dose slices as new fits."""
    import numpy as np
    a=np.asarray(array,float)
    require(a.shape[:3]==(16,2,16) and np.isfinite(a).all(),"invalid crossing")
    gen=rng(group,"reserve-summary","both","paired-bootstrap",0)
    m=gen.multinomial(16,np.ones(16)/16,2000)/16
    b=gen.multinomial(16,np.ones(16)/16,2000)/16
    result={}
    for i,t in enumerate(TRANSFERS):
        x=a[:,i,:,:]
        denominator=x[:,:,2] if support else np.ones((16,16))
        count=int(round(denominator.sum()*50))
        rec=dict(mean=x.mean((0,1)),eligible=count,paired=12800,
                 fits=16,blocks=16,worlds=800)
        if count==0:
            result[t]=dict(rec,candidate=None,rival=None,gain=None,ci95=None,
                           reason="no free correction")
            continue
        delta=x[:,:,1]-x[:,:,0]
        estimates=np.einsum("ij,jk,ik->i",m,delta,b,optimize=True)
        den=np.einsum("ij,jk,ik->i",m,denominator,b,optimize=True)
        if not (den>0).all():
            raise ValueError("bootstrap lost support")
        def ci(v):
            return np.quantile(v,[.025,.975]).tolist()
        result[t]=dict(rec,candidate=x[:,:,0].sum()/denominator.sum(),
                       rival=x[:,:,1].sum()/denominator.sum(),
                       gain=delta.sum()/denominator.sum(),ci95=ci(estimates/den),
                       fit95=ci((m@delta.sum(1))/(m@denominator.sum(1))),
                       block95=ci((b@delta.sum(0))/(b@denominator.sum(0))))
    return result


def checked_blocks(root,meta):
    reg=list(roster(meta["token"],"primary"))
    require(len(reg)==len(meta["records"])==1536 and meta["packet"]==PACKET,"inventory")
    for spec,receipt in zip(reg,meta["records"],strict=True):
        require(spec["id"]==receipt["id"] and spec["rep"]==receipt["rep"],"order")
        cached=decompress(root/(spec["id"]+".z"))
        require(cached["seal"]==receipt and digest(encode(cached["blocks"]))==receipt["block_sha"],
                "altered verified cache")
        yield spec,cached["blocks"]


def write_report():
    import numpy as np
    home,_=paths()
    root=home/"verified-reserve"
    meta=read(root/"audit.json")
    folder=BASE/"results/v36/reserve"
    folder.mkdir(exist_ok=True)
    totals=Counter()
    prices=Counter()
    grouped=defaultdict(list)
    for spec,blocks in checked_blocks(root,meta):
        grouped[(spec["group"],tuple(spec["levels"]))].append(blocks)
    for r in meta["records"]:
        totals[r["group"]]+=1
        prices[r["group"]]+=r["cpu"]
    save(folder/"RECEIPTS.json",meta)
    index={}
    for group,fields in FIELDS.items():
        cells=[]
        for (bank,levels),units in grouped.items():
            if group!=bank:
                continue
            require(len(units)==16 and all(len(run)==32 for run in units),"incomplete seed group")
            for label in sorted(units[0][0]):
                data=np.asarray([[row[label] for row in run] for run in units],float)
                require(data.shape==(16,32,len(fields)),f"{group} field mismatch")
                data=data.reshape(16,2,16,len(fields))
                values=crossed(data,group,group=="R5-I")
                if group=="R1-A":
                    alt=crossed(data[:,:,:,[0,2]],group)
                    for tr in TRANSFERS:
                        values[tr]["lookup_gain"]=alt[tr]["gain"]
                        values[tr]["lookup_ci95"]=alt[tr]["ci95"]
                cells.append(dict(levels=levels,condition=label,results=values))
        dest=folder/(group+".json")
        save(dest,dict(group=group,fields=fields,measured_seed_jobs=totals[group],
                       worker_cpu_seconds=prices[group],cells=cells))
        index[group]=dict(jobs=totals[group],conditions=len(cells),file=dest.name,
                          cpu=prices[group],sha256=sha(dest))
        print(group,index[group]["jobs"],"jobs",len(cells),"slices",round(prices[group],2),"CPU seconds")
    save(folder/"INDEX.json",dict(packet=PACKET,token=meta["token"],draws=2000,
        groups=index,receipt_sha=sha(folder/"RECEIPTS.json"),attempts=meta["attempts"],
        excluded=meta["pilots"],registered=1536,total_slices=sum(v["conditions"] for v in index.values()),
        status="descriptive",interpretation="Correlated panels. No pooled sample size."))
    status_path=folder.parent/"CURRENT_STATUS.json"
    status=read(status_path)
    status.update(first_reserve=dict(registered=1536,verified=len(meta["records"]),
        verified_utc=meta["verified_utc"],queue_state="drained",index="reserve/INDEX.json",
        captured_charges_through_reserve=meta["charges"],checked_on_gear=1))
    save(status_path,status)


if __name__=="__main__":
    priority()
    write_report()
