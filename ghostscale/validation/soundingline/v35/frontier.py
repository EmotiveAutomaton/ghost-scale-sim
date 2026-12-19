"""Select nested command ties on development only. Compare frozen rules on new layouts."""
from time import perf_counter_ns
import numpy as np
from . import rates,stats,world

SIZES=(1,2,4,8,16)
LABELS=tuple(str(k) for k in SIZES)+("smooth",)


def split(idx,action):
    n=np.bincount(idx,minlength=16)
    sums=np.zeros((16,action.shape[1]))
    np.add.at(sums,idx,action)
    def mean(lo,hi):
        return sums[lo:hi].sum(0)/max(n[lo:hi].sum(),1)
    def energy(lo,hi):
        return (mean(lo,hi)**2).sum()*n[lo:hi].sum()
    groups=[(0,16)]
    tables={}
    while True:
        if len(groups) in SIZES:
            matrix=np.zeros_like(sums)
            for lo,hi in groups:
                matrix[lo:hi]=mean(lo,hi)
            tables[str(len(groups))]=matrix
        if len(groups)==16:
            return tables
        _,a,b,pos=max((energy(a,i)+energy(i,b)-energy(a,b),a,b,i)
                      for a,b in groups for i in range(a+1,b))
        groups.remove((a,b))
        groups.extend(((a,pos),(pos,b)))


def fit(f,phase,seed,bio):
    learner=rates.training(f,"choice-"+phase,seed,bio,f=="E")
    p,_=rates.channel(learner["features"]@learner["project"],1.)
    z=rates.message(p,learner["draw"])
    tables=split(np.floor(z+.5).astype(int),learner["teacher"])
    tables["smooth"]=rates.ridge(rates.basis(z,"smooth"),learner["teacher"])
    return learner,tables


def evaluate(f,model,decoders,t,bio):
    trials={}
    errors=[]
    for key,d in decoders.items():
        mode="smooth" if key=="smooth" else "discrete"
        result,bits=rates.rollout(t,bio,model,mode,1.,d,history=f=="E")
        trials[key]=result["cost"]
        errors.append(max(abs(np.asarray(bits)-1)))
    return trials,max(errors)


def counts(phase):
    n=40 if phase=="pilot" else 200
    rows=[]
    for key in (0,1,4,13,24,"smooth","overlap","random labels"):
        guesses=[]
        for rep in range(n):
            gen=stats.rng("counts",phase,key,"responses",rep)
            if type(key)==int:
                y=gen.permutation(np.arange(600)%max(1,key))+(1 if key else 0)
            elif key=="smooth":
                y=np.linspace(.5,3,600)**2
            elif key=="overlap":
                y=gen.integers(2,size=(600,2)).sum(1)
            else:
                y=gen.permutation(np.ones(600))
            observed=y+gen.normal(0,.03,600)
            guesses.append(0 if abs(observed).max()<.2 else 1+int((np.diff(np.sort(observed))>.4).sum()))
        rows.append(dict(panel=key,trials=n,correct=guesses.count(key) if type(key)==int else None,
                         multiple=sum(g>1 for g in guesses),range=[min(guesses),max(guesses)]))
    return rows


def controls():
    result=rates.controls()
    stats.controls("selection")
    idx=np.repeat(np.arange(16),3)
    target=(idx[:,None]>=8).astype(float)
    z=split(idx,target)
    assert np.abs(z["1"]-.5).max()<1e-10
    assert np.array_equal(z["2"][idx],target)
    assert all(not np.any(t) for t in split(idx,target*0).values())
    assert len(np.unique(z["2"]))==2
    return dict(**result,split=True,empty_command=True)


def measure(phase):
    ns,b,w=stats.dimensions(phase)
    choices=[]
    comparisons=[]
    charge=.001*np.array([1,2,4,8,16,16])
    high=0.
    for f in ("D","E"):
        for bio in (False,True):
            dev=world.make(f+"-select","development-"+phase,"development",b*w)
            picks=[]
            held={name:[] for name in ("topology","roles")}
            for rep in range(ns):
                learner,controllers=fit(f,phase,rep,bio)
                train,error=evaluate(f,learner,controllers,dev,bio)
                high=max(high,error)
                risk=np.array([train[k].mean() for k in LABELS])
                optimum=(risk+charge).argmin()
                discrete=LABELS[(risk[:-1]+charge[:-1]).argmin()]
                picks.append(dict(seed=rep,penalized=LABELS[optimum],raw=LABELS[risk.argmin()],
                                  discrete=discrete,development=risk,prices=charge))
                for graph in held:
                    tape=world.make(f+"-select",phase,graph,b*w)
                    scores,error=evaluate(f,learner,{k:controllers[k] for k in (discrete,"smooth")},tape,bio)
                    high=max(high,error)
                    held[graph].append(np.stack((scores[discrete],scores["smooth"])))
            choices.append(dict(family=f,world=world.NAMES[int(bio)],selection=picks))
            for graph,arr in held.items():
                scores=np.stack(arr)
                delta=scores[:,1]-scores[:,0]
                comparisons.append(dict(family=f,world=world.NAMES[int(bio)],graph=graph,
                    costs=scores.mean((0,2)),gain=stats.crossed(delta,f+"-select",phase,graph+str(bio))))
    return dict(choices=choices,comparisons=comparisons,gates=counts(phase),max_rate_error=high,
                opportunities=dict(enriched=.5,unfiltered=float(np.mean(dev.initial[:,0]<-1.25))))


def verify(z):
    assert len(z["choices"])==4 and len(z["comparisons"])==8 and z["max_rate_error"]<1e-4
    for item in z["choices"]:
        for sel in item["selection"]:
            risk=np.array(sel["development"])+np.array(sel["prices"])
            assert LABELS[int(np.argmin(risk))]==sel["penalized"]
            assert LABELS[int(np.argmin(risk[:-1]))]==sel["discrete"]
    for row in z["comparisons"]:
        stats.check_crossed(row["gain"])
        assert abs(row["costs"][1]-row["costs"][0]-row["gain"]["mean"])<1e-10
    gate=all(r["trials"]==200 and (r["correct"]>=160 if r["correct"] is not None else r["multiple"]<=20)
             for r in z["gates"] if r["panel"]!="overlap")
    return dict(selection_verified=True,planted_response_gate=gate,mechanism="unresolved")


def profile():
    rows=[]
    for f in ("D","E"):
        t=world.make(f,"benchmark","topology",200)
        for bio in (False,True):
            start=perf_counter_ns()
            model,controllers=fit(f,"benchmark",0,bio)
            train=(perf_counter_ns()-start)/1e9
            for key in ("4","smooth"):
                times=[]
                for _ in range(13):
                    start=perf_counter_ns()
                    evaluate(f,model,{key:controllers[key]},t,bio)
                    times.append((perf_counter_ns()-start)/1e9)
                mean=float(np.mean(times[1:]))
                rows.append(dict(family=f,world=world.NAMES[int(bio)],rule=key,fit_seconds=train,
                    batch=200,steps=8,cold_seconds=times[0],warm_seconds=mean,
                    p95_batch_seconds=float(np.quantile(times[1:],.95)),seconds_per_step=mean/1600,
                    coefficient_bytes=model["project"].nbytes+controllers[key].nbytes,
                    amortized_seconds={str(n):train/n+mean/1600 for n in (100,10000,1000000)}))
    return rows
