"""This is a demonstration in a made world, not evidence about people."""
from collections import defaultdict
import numpy as np
from .design import require,BOOT,TRANSFERS,DOSES,COSTS,RESERVE,COUNTS
from .stats import means,summary,crossed
from . import schemas as s


def eq(a,b,msg):
    require(np.shape(a)==np.shape(b) and np.allclose(a,b,atol=1e-9,rtol=0),msg)


def limits(sim):
    # Direct interpolation of order statistics, independent of numpy quantile.
    ordered=np.sort(sim,axis=0)
    return (.025*ordered[49]+.975*ordered[50],.975*ordered[1949]+.025*ordered[1950])


def verify(unit,c,row,rng,full=True):
    """Recompute all calls and both tails from archived person, room, life or block values."""
    fam=unit[0]
    result=row["estimate"]
    if fam=="P":
        x=np.asarray(row["loss"])
        require(x.shape==(row["fold"],6) and row["people"]==5*row["fold"] and
                (not full or row["people"]==1400),"held people")
        mu=x.mean(0)
        sim=means(x,rng)
    else:
        x=np.asarray(row["raw"])
        if fam=="M":
            require(x.ndim==2 and x.shape[1]==43 and (not full or len(x)==50),"rooms")
            require((x[:,42]==c["n"]*(c["n"]-1)**2).all() and
                    (x[:,38]+x[:,40]==x[:,42]).all(),"projection denominators")
            require((x[:,4:8]+x[:,8:12]==1).all() and (x[:,26:31].sum(1)==c["n"]*6).all(),
                    "votes and turns")
            eq(row["counts"],x[:,12:].sum(0),"public reader counts")
            scale=18*c["n"]
            points=x[:,:4]/scale
            diffs=points[:,[3,3,2,3]]-points[:,[2,1,1,0]]
            y=np.column_stack((diffs,points,x[:,4:12],points*x[:,8:12]))
            eq(np.ptp(x[:,:4],axis=1).max(),row["max_spread"],"identical trade")
            net=np.rint(diffs.sum(0)*scale)
            require(bool(row["tie"])==bool((50*abs(net[:3])<=scale*len(x)).all()),"tie")
            mu=y.mean(0)
            sim=means(y,rng)
        elif fam=="R":
            require(x.shape==(row["n"],len(row["arms"]),7) and (not full or len(x)==200),"life grid")
            eq(x.mean(0),row["mean"],"scores")
            target=row["target"]
            y=x[:,target:target+1,:3]-x[:,:,:3]
            mu=y.mean(0)
            sim=means(y,rng)
        else:
            require(x.ndim==5 and x.shape[2]==2 and (not full or x.shape[:2]==(16,16)),"crossing")
            eq(x.mean((0,1)),row["mean"],"transfer prices")
            if unit=="S1":
                eq(np.ptp(x[...,3:,:],axis=3).max(),row["oracle"],"oracle")
                eq(np.ptp(x[...,:3,:],axis=3).max(),row["single"],"single")
                ref=x[...,1,0].mean((0,1))
                y=(x[...,[1,2],0]-x[...,[0,1],0])/ref[None,None,:,None]
            else:
                post=x[...,2]
                gain=post[...,1]-post[...,4]
                gap=post[...,1]-post[...,0]
                y=np.stack([gain-.85*gap,gap,gain],axis=3)
                eq(np.mean(row["width"],axis=0)/256,row["cost"],"attention")
            mu=y.mean((0,1))
            sim=crossed(y,rng)
            eq(sim,row["paired"],"paired draws")
    lo,hi=limits(sim)
    for name,value in (("estimate",mu),("low",lo),("high",hi)):
        eq(result[name],value,name)
    if fam=="P":
        win=int(mu[0]>=.005 and lo[0]>0)-int(mu[0]<=-.005 and hi[0]<0)
        require(row["win"]==win,"sign")
        eq((mu[1:]>=.005)&(lo[1:]>0)&(np.array(row["beta"])[1]>0),row["arrows"],"individual terms")
    elif fam=="M":
        eq((50*net>=scale*len(x))&(lo[:4]>1e-12),row["calls"],"surplus call")
    elif fam=="R":
        eq((mu>=.02*abs(x.mean(0)[:,:3]))&(lo>0),row["calls"],"life contrasts")


def ratio(num,den):
    return float(num/den) if den else None


def compact(row):
    return {k:v for k,v in row.items() if k not in ("raw","loss")}


def reduce_cell(unit,c,rows,rng,stage):
    n=len(rows)
    require(n>0,"missing cell")
    def col(k):
        return np.array([r[k] for r in rows])
    def avg(k):
        return col(k).mean(0)
    estimates=np.array([r["estimate"]["estimate"] for r in rows])
    overall=summary(estimates.mean(0),means(estimates,rng))
    obj=dict(cell=c,n=n,contrast=overall)
    if unit[0]=="P":
        winners=col("win")
        low=np.array([r["estimate"]["low"] for r in rows])
        retained=(estimates[:,1:]>=.005*c["steps"])&(low[:,1:]>0)&(col("beta")[:,1,:]>0)
        obj.update(b=int((winners>0).sum()),a=int((winners<0).sum()),ties=int((winners==0).sum()),
                   per_decision={k:v/c["steps"] for k,v in overall.items()},
                   ki_arrows=retained.sum(0),
                   arrows=col("arrows").sum(0),naive=col("naive").sum(0),
                   available=col("observed").sum(0),ols=avg("ols"),beta=avg("beta"),floor=avg("floors"))
    if unit[0]=="M":
        calls=col("calls").sum(0)
        sums=col("counts").sum(0)
        true=sums[10:14]
        obj.update(calls=calls,untied=int((~col("tie").astype(bool)).sum()),
                   unequal=int((col("max_spread")>0).sum()),
                   correct=ratio(sums[2],sums[3]),false=ratio(sums[4],sums[5]),
                   positive=int(sums[3]),negative=int(sums[5]),query_rate=sums[6]/(n*50),
                   dominated=sums[7]/(n*50),foregone=ratio(sums[8],sums[9]),
                   unmet=sums[8]/(n*50*18*c["n"]),frontier=sums[9]/(n*50),
                   honest=ratio(true[0],true[1]),partisan=ratio(true[2],true[3]),
                   mean_error=sums[19:25]/(n*50),turns=sums[14:19],
                   projection_sensitivity=ratio(sums[25],sums[26]),
                   projection_false=ratio(sums[27],sums[28]),
                   projection_mae=ratio(sums[29],sums[30]),projection_counts=sums[25:],
                   raw_points=overall["estimate"][4:8]*18*c["n"])
    if unit[0]=="R":
        ref=col("exact")[0]
        require(all(np.array_equal(u,ref) for u in col("exact")),"varying Bellman value")
        obj.update(arms=rows[0]["arms"],exact=ref,empirical=avg("mean"),calls=col("calls").sum(0),
                   maximum_score_error=float(np.max(abs(avg("mean")[:,:3]-ref[:,:3]))),
                   winner=np.argmax(ref[:,:3],axis=0))
        if c["world"]=="slip":
            obj["false"]=int(sum(np.any(np.asarray(x["calls"])[x["arms"].index("warm-single")]) for x in rows))
        if c["world"]=="vent":
            obj["false"]=int(sum(np.any(np.asarray(x["calls"])[:,1:]) for x in rows))
    if unit[0]=="S":
        boot=avg("paired")
        obj.update(costs=avg("mean"),paired=summary(estimates.mean(0),boot),
                   tails=(1+(boot<=0.).sum(0))/(BOOT+1))
        if unit=="S1":
            unequal=col("single")>1e-10
            obj.update(oracle=col("oracle").max(),single=int(unequal.sum()),
                       pairs=[int(v.sum()) for v in np.array_split(unequal,max(1,n//20))],
                       fidelity=avg("fidelity"))
        else:
            obj.update(fee=avg("cost"),width=avg("width"),threshold=avg("surprise"))
    return obj


def monotone(values):
    # Ties, including saturation, are retained. No fitting an isotonic curve to force passage.
    return all(a<=b+1.e-12 for a,b in zip(values,values[1:]))


def p_gate(rows,bad,notes):
    groups=defaultdict(dict)
    for i,t in enumerate(rows):
        c=t["cell"]
        key=c["r"],c["steps"],c["logged"]
        groups[key][c["world"],c["dose"]]=t
    for key,group in groups.items():
        n=group["none",0.]["n"]
        require(len(group)==11 and all(t["n"]==n for t in group.values()),"P roster")
        null=[group[w,0.]["b"]+group[w,0.]["a"] for w in ("none","selection")]
        if max(null)>n*.1 or sum(null)>n*35/200:
            bad.append(dict(group=key,reason="null or selection",calls=null,n=n))
        trends={}
        for world,right,wrong in (("weights","a","b"),("arrows","b","a")):
            dose=[group[world,x] for x in DOSES]
            counts=[t[right] for t in dose]
            errors=[t[wrong] for t in dose]
            if max(errors)>n*.05 or not monotone(counts):
                bad.append(dict(group=key,reason=world,correct=counts,wrong=errors,n=n))
            trends[world]=counts
        notes.append(dict(group=key,null=null,by_dose=trends))


def m_gate(rows,bad,notes):
    grid={(t["cell"]["n"],t["cell"]["c"]):t for t in rows if t["cell"]["world"]=="room"}
    require(len(grid)==16,"M1 roster")
    if grid[2,0.]["untied"]>20:
        bad.append(dict(reason="two seats",count=grid[2,0.]["untied"]))
    ident=sum(t["unequal"] for t in rows if t["cell"]["world"]=="identical")
    if ident:
        bad.append(dict(reason="identical utility",count=ident))
    null=[int(grid[n,0.]["calls"][0]) for n in (3,4,5)]
    notes.append(dict(two=grid[2,0.]["untied"],identical=ident,rivals=null))
    if sum(null)>45 or max(null)>20:
        bad.append(dict(reason="public rival",counts=null))
    # Do not condition on successful trades. Evaluate every specified dose and group size.
    for metric in ("unmet",0,1):
        def get(n,c):
            t=grid[n,c]
            return t[metric] if isinstance(metric,str) else t["contrast"]["estimate"][metric]
        for n in (3,4,5):
            trend=[get(n,c) for c in COSTS]
            notes.append(dict(metric=metric,n=n,values=trend))
            if not monotone(trend):
                bad.append(dict(reason="conformity ordering",metric=metric,n=n,values=trend))
        for c in COSTS[1:]:
            trend=[get(n,c) for n in (3,4,5)]
            if not monotone(trend):
                bad.append(dict(reason="size ordering",metric=metric,c=c,values=trend))


def r_gate(rows,bad,notes):
    for t in rows:
        world=t["cell"]["world"]
        if world not in ("vent","slip"):
            continue
        x=np.asarray(t["exact"])
        if world=="slip":
            i=t["arms"].index("warm-single")
            passed=np.allclose(x[i,:3]-x[5,:3],.04,rtol=0,atol=1e-10)
        else:
            passed=x[0,0]>max(x[1:,0]) and np.ptp(x[:,1:3],axis=0).max()<1.e-10
        note=dict(world=world,half=t["cell"]["half"],false=t["false"],n=t["n"],exact=bool(passed))
        notes.append(note)
        if not passed or t["false"]:
            bad.append(dict(reason="control",**note))


def qualify(unit,rows):
    bad=[]
    notes=[]
    if unit[0]=="P":
        p_gate(rows,bad,notes)
    if unit=="M1":
        m_gate(rows,bad,notes)
    if unit==RESERVE[1]:
        ident=sum(t["unequal"] for t in rows if t["cell"]["world"]=="identical")
        null=[int(t["calls"][0]) for t in rows if t["cell"]["world"]=="room" and t["cell"]["c"]==0]
        require(len(null)==3,"larger room calibration")
        notes.append(dict(identical=ident,rivals=null))
        if ident or sum(null)>45 or max(null)>20:
            bad.append(dict(reason="larger room controls",identical=ident,rivals=null))
    if unit in ("R1",RESERVE[2]):
        r_gate(rows,bad,notes)
    if unit=="S1":
        for t in rows:
            note=dict(k=t["cell"]["k"],oracle=t["oracle"],differing=t["pairs"])
            if t["oracle"]>1e-10 or t["cell"]["k"]==1 and max(t["pairs"])>3:
                bad.append(dict(reason="oracle or single",**note))
            notes.append(note)
    return dict(passed=not bad,failures=bad,checks=notes)


def holm(one,two):
    groups={t["cell"]["k"]:t for t in one}
    parts=[(groups[k],idx) for k,idx in ((8,0),(3,1),(4,1))]
    tests=[max(np.max(np.asarray(t["tails"])[:,j]) for t,j in parts)]
    criteria=[all((np.asarray(t["paired"]["estimate"])[:,j]>=.02).all() and
                  (np.asarray(t["paired"]["low"])[:,j]>0).all() for t,j in parts)]
    second,=[t for t in two if t["cell"]["reversal"]]
    tests.append(max(np.asarray(second["tails"])[:,0]))
    paired=second["paired"]
    mean=np.asarray(paired["estimate"])
    criteria.append(bool((mean[:,1]>0).all() and (mean[:,0]>=0).all() and
                         (np.asarray(paired["low"])[:,0]>0).all() and second["fee"][4]<.25))
    order=np.argsort(tests,kind="stable")
    passed=True
    answer={}
    for rank,i in enumerate(order):
        bar=.05/(2-rank)
        passed=bool(passed and tests[i]<=bar)
        answer["S"+str(i+1)]=dict(share=tests[i],bar=bar,step=passed,
                                     criterion=criteria[i],met=bool(passed and criteria[i]))
    return answer
