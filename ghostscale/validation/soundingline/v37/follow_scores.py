"""This is a demonstration in a made world, not evidence about people."""
from itertools import product
import numpy as np
from runners import audit_v37 as audit
from . import a, a_follow as af, b, calibrate as cal, comparisons, d, f, h, follow as p
from .base import TRANSFERS, require, stream


def reduce_block(unit, stage, cell, row):
    """Derive cell statistics from acts, prices, fitted laws and held forecast errors."""
    m,blocks,n = a.SCHEDULE[stage][:3]
    require(len(row)==blocks, "blocks")
    def one(data):
        out = {}
        if unit=="A2":
            require(set(data)==set(map(str,a.COMMANDS)), "A2 commands")
            for k,arms in data.items():
                for name in ("shared","private"):
                    arm=arms[name]
                    x=np.asarray(arm["error"])
                    require(x.shape==(6,n) and x.min()>=0 and
                            abs(arm["direct_price"]-.05*(.85**2+.25))<1e-12, "prefixes")
                    out[k+"-"+name]=np.r_[x.mean(1),np.mean(arm["physical"])]
        elif unit in ("A3","A4"):
            require(len(data)==(20 if unit=="A3" else 10),"learner arms")
            for key,v in data.items():
                comp=np.asarray(v["components"])
                steps=np.asarray(v["step"])
                require(comp.shape==(n,3) and steps.shape==(cell["life"],) and
                        np.allclose(comp[:,1],.0125) and
                        abs(comp.sum(1).mean()-steps.mean())<1e-9, "cost ledger")
                out[key]=np.r_[comp.mean(0),steps]
                if unit=="A4":
                    out[key+"-count"]=sum(v["wide"])
        elif unit=="D":
            require(set(data)==set(d.WORLDS),"D generators")
            for key,v in data.items():
                require(np.asarray(v["action"]).shape==(n,60) and
                        np.allclose(np.sum(v["attended"],1)*.15,v["charges"]), "D ledger")
                actions=np.asarray(v["action"])
                # Direct sequential count formula, independent of the batched reader.
                counts=np.ones((n,5))
                cost=np.zeros(n)
                for j in range(60):
                    k=actions[:,j]
                    if j>=30:
                        cost+=np.log(5+j)-np.log(counts[np.arange(n),k])
                    counts[np.arange(n),k]+=1
                require(np.allclose(v["scores"]["plain"],cost/30,atol=1e-10,rtol=0), "plain")
                out[key]=[np.mean(v["scores"][r]) for r in d.NAMES]+[np.mean(v["charges"])]
        else:
            require(set(data)==set(b.WORLDS), "B generators")
            for key,v in data.items():
                require(np.asarray(v["choices"]).shape==(n,60) and
                        np.asarray(v["loss"]).shape==(n,2),"conflicts")
                out[key]=np.mean(v["loss"],axis=0)
        return out
    parts=[one(v) for v in row]
    return {k:np.array([part[k] for part in parts]) for k in parts[0]}


def verify(unit,stage,c,r,v,locks):
    if unit=="D" and stage=="cut":
        require(v["surprise"]>0 and v["free"]>0, "surprise")
        return v
    if unit=="D" and stage=="pilot":
        require(set(v)==set(d.WORLDS), "reader pilots")
        return v
    if unit in p.CROSSED:
        return reduce_block(unit,stage,c,v)
    if unit in p.SPEED and stage=="moments":
        require(v["n"]==40000 and np.shape(v["lag"])==(4,4),"moment")
        return v
    if unit[0] in "EGC":
        w = "E" if unit.startswith("E") else unit+stage
        cfg=p.cfg(unit,stage,c,r)
        q=locks.get("C",{})
        reconstructed=audit.independent(w,dict(result=v),cfg,q)
        require(reconstructed==cal.summarize(w,cfg,v,q,r),"independent ruling")
        if w=="E":
            require(v["draws"]==2000 and all((n is None)==(v["values"][key] is None)
                    for key,n in v["rejected"].items()),"missing regression")
        return reconstructed
    if unit.startswith("F"):
        scores=np.array(v["expected"])
        f.control(c,scores)
        x=v["lives"]
        n=40 if stage=="pilot" else 200
        require(len(x["offers"])==n and np.sum(x["offers"])>0, "offer support")
        direct=np.column_stack((np.sum(x["votes"],axis=0)/np.sum(x["offers"]),
                                np.mean(x["life"],axis=0)))
        require(np.allclose(direct,v["generated"],atol=1e-10,rtol=0) and
                np.allclose(scores[0],[1,1-c["regret"]*c["loss"],6*(1-c["regret"]*c["loss"])]) and
                np.allclose(scores[2,:2],[c["accuracy"]*z-.25*(1-c["accuracy"])
                                         for z in (c["share"],1)]), "score reconstruction")
        return dict(expected=scores,generated=direct,winners=scores.max(0)-scores<=1e-10,
                    question=scores[3]-scores[:3].max(0),versus_do=v["versus_do"],
                    lag=sum(x["settlement_lag"])/sum(x["offers"]))
    if unit.startswith("H"):
        labels=np.asarray(v["mediators"],bool)
        require(labels.sum()==round(c["share"]*c["users"]) and
                np.array_equal(np.sum(v["games"],axis=1),200*np.bincount(labels.astype(int),minlength=2))
                and all(sum(np.asarray(v["totals"])[labels==j])==sum(v["gross"][j])
                        for j in range(2)), "type totals")
        return v
    if unit=="D3":
        require(len(v["by_agent"])==c["users"] and
                all(x==c["count"] for x in v["observed"]) and
                (v["limits"][0]>0)==v["positive"], "D3")
        return v["positive"]
    require(unit=="B2" and len(v["choices"])==256 and len(v["prefix"])==9,"B2")
    return v


def summarize(unit,stage,c,verified,raw):
    s=p.split(unit,stage)
    if unit=="D" and stage=="cut":
        return {k:np.mean([v[k] for v in verified]) for k in ("surprise","free")}
    if unit=="D" and stage=="pilot":
        return {w:d.lock([v[w] for v in verified]) for w in d.WORLDS}
    if unit in p.CROSSED:
        return {key:np.asarray([v[key] for v in verified]) for key in verified[0]}
    if stage=="moments":
        n=sum(x["n"] for x in verified)
        mean=np.sum([x["sx"] for x in verified],axis=0)/n
        return dict(mean=mean,cov=np.sum([x["ss"] for x in verified],axis=0)/n-np.outer(mean,mean),
                    lag=np.sum([x["lag"] for x in verified],axis=0)/(n*79/80)-np.outer(mean,mean))
    if unit[0] in "EGC":
        wave=unit[0]
        calls=cal.tally([{k:v.get(k) for k in verified[0]} for v in verified])
        out=dict(cell=c,n=len(raw),counts=calls,detail=audit.summarize(wave,raw))
        if wave=="E":
            out["rejected"]={k:sum(v["rejected"][k] or 0 for v in raw) for k in raw[0]["rejected"]}
        if wave=="G":
            paired=20 if unit=="Gtwo" and stage=="primary" else len(raw)
            require(calls["ceiling_current"]["available"]==paired,"ceiling support")
            if stage=="pilot":
                i=int(c["world"]=="lagged")
                x=np.array([v["ceiling"]["estimate"][i] for v in raw])
                se=np.array([v["ceiling"]["se"][i] for v in raw])
                out["check"]=dict(mean=x.mean(),sem=x.std(ddof=1)/np.sqrt(40),
                                  covered=int((abs(x-.25)<=1.96*se).sum()))
        return out
    if unit.startswith("F"):
        return verified[0]
    if unit.startswith("H"):
        return h.summarize(c,s,verified) if stage=="primary" else dict(panels=len(verified))
    if unit=="D3":
        return dict(positive=sum(verified),n=len(raw),gain=np.mean([v["by_agent"] for v in raw]),
                    charges=np.mean([v["charges"] for v in raw]))
    return b.counts(verified,c["world"]) if stage=="primary" else dict(panels=len(verified))


def crossed(unit,stage,grid):
    m,blocks=a.SCHEDULE[stage][:2]
    g=stream(unit[0],p.split(unit,stage),dict(namespace=grid[0][0]["namespace"]),"crossed",0)
    draws=[g.multinomial(n,np.full(n,1/n),size=2000)/n for n in (m,blocks)]
    series={(c["transfer"],c["life"]):v for c,v in grid}
    def pair(life,key):
        return np.stack([series[t,life][key] for t in TRANSFERS],axis=1)
    if unit=="B":
        return comparisons.b1({w:pair(60,w) for w in b.WORLDS},draws)
    if unit=="D":
        prices={w:{key:pair(60,w)[...,i] for i,key in enumerate(d.NAMES)} for w in d.WORLDS}
        result=comparisons.d1(prices,draws)
        result["charges"]={w:pair(60,w)[...,-1].mean((0,2)) for w in d.WORLDS}
        return result
    if unit=="A2":
        result={}
        for k in a.COMMANDS:
            left,right=[pair(65,str(k)+"-"+z) for z in ("shared","private")]
            delta=right-left
            def summary(x):
                means=x.mean((0,2))
                return dict(first=[af.first_prefix(v[:-1]) for v in means],error=means[:,:-1],physical=means[:,-1])
            result[str(k)]=dict(shared=summary(left),private=summary(right),
                gains=[comparisons.paired(delta[...,i],draws,0.) for i in range(6)])
        tie=all(np.all(np.abs(g["estimate"])<=.02) for g in result["0"]["gains"])
        return dict(table=result,gate=bool(tie))
    if unit=="A3":
        out=[]
        for count,turn in product((0,4),af.ANGLES[1:]):
            def values(life,angle,z):
                return pair(life,f"{count}-{angle}-{z}")
            cold={n:values(n,None,0)[...,3:].mean((0,2,3)) for n in af.LENGTHS}
            for life in af.LENGTHS:
                seeded=values(life,turn,0)
                base=values(life,None,0)
                means=seeded[...,3:].mean((0,2,3))
                signed=(values(life,turn,1)-values(life,None,1))[...,3+life//2:].mean((0,2))
                out.append(dict(commands=count,rotation=turn,life=life,
                    seeded=seeded[...,:3].mean((0,2)),cold=base[...,:3].mean((0,2)),
                    gain=comparisons.paired((base-seeded)[...,3:].mean(-1),draws,0.),
                    extra=[af.extra_life({n:v[i] for n,v in cold.items()},life,means[i]) for i in range(2)],
                    post=signed,harm=[af.post_change(row) for row in signed]))
        return dict(table=out,control="Report any positive smooth-world gain against the interpretation.")
    out=[]
    for share in af.SHARES:
        fixed=pair(128,f"{share}-0")[...,3:]
        changed=pair(128,f"{share}-1")[...,3:].mean((0,2))
        size=blocks*a.SCHEDULE[stage][2]
        require(np.all(pair(128,f"{share}-0-count").sum(-1)==round(size*share)), "prior shares")
        out.append(dict(share=share,still=fixed.mean((0,2,3)),after=changed,
                        recovery=[af.recovery(x) for x in changed],
                        saving=comparisons.paired((pair(128,"0.0-0")[...,3:]-fixed).mean(-1),draws,0.)))
    return dict(table=out)


def outcome(unit,stage,grid):
    if unit=="D" and stage in ("cut","pilot"):
        return {c["transfer"]:v for c,v in grid}
    if stage=="moments":
        return grid[0][1]
    if stage=="pilot":
        if unit.startswith("E"):
            return dict(gate=all(v["counts"]["shift"]["available"]==40 for c,v in grid),
                        checks=[v for c,v in grid])
        if unit.startswith("G"):
            terms=[v["check"] for c,v in grid]
            return dict(gate=all(abs(t["mean"]-.25)<=2*t["sem"] and t["covered"]>=34 for t in terms),
                        terms=terms)
        return dict(cells=len(grid),qualified=True)
    if unit in p.CROSSED:
        return crossed(unit,stage,grid)
    if unit.startswith(("C","G","E")):
        tables=[v for c,v in grid]
        if unit=="Erepair":
            gates=cal.gates("E",tables)
            return dict(tables=tables,gates=gates,gate=gates["passed"])
        return dict(tables=tables)
    rows=[({k:v for k,v in c.items() if k!="namespace"},r) for c,r in grid]
    if unit.startswith("F"):
        require(len(rows)==7776,"score grid")
        threshold=[dict(setting={k:v for k,v in rows[i][0].items() if k!="accuracy"},
                        bounds=f.threshold(rows[i:i+6])) for i in range(0,len(rows),6)]
        by_fee={str(fee):np.sum([np.asarray(r["question"])>1e-10
                                 for c,r in rows if c["fee"]==fee],axis=0) for fee in f.PRICES}
        return dict(tables=rows,threshold=threshold,asking=by_fee,gate=True)
    if unit.startswith("H"):
        result=dict(tables=rows)
        if unit=="H":
            null,=[v for c,v in rows if c["world"]=="labels"]
            result.update(gate=null["passed"],tipping=h.tipping(rows))
        return result
    if unit=="D3":
        first={}
        for t,n in product(TRANSFERS,(80,200,800)):
            curve=[(c["count"],v["positive"]) for c,v in rows if c["transfer"]==t and c["users"]==n]
            first[f"{t}-{n}"]=next((k for k,m in curve if m>=160),None)
        return dict(tables=rows,first=first)
    require(unit=="B2","unknown endpoint")
    return dict(tables=rows)
