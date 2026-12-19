"""Held transfer and structural sensitivity experiments against frozen primary fits."""
import numpy as np
from .protocol import ensure_live
from .common import stream,tape,softmax,nll,pick
from .world import make
from .fit import rollout
from .codec import dims,receive,send
from . import h,i


def design():
    items=[]
    for a in (200,20,80,400):
        for saving in (.11,0.,.055):
            for omission in (.05,0.,.01,.20):
                items.append(("R2","C",[a,saving,omission]))
    for layout in range(12):
        for family in "AB":
            items.append(("R1",family,[layout]))
    for family in "HI":
        for noise in (.5,.1,1.):
            items.append(("R5",family,[noise]))
    for d in (5,3,9):
        for m in (8,4,16):
            for family in "AB":
                items.append(("R6",family,[d,m]))
    ranks={"R1":0,"R2":1,"R5":2,"R6":3}
    # Interleave banks in their internal priority order before deeper grids.
    by_bank={k:[a for a in items if a[0]==k] for k in ranks}
    return [v[j] for j in range(max(map(len,by_bank.values()))) for v in by_bank.values() if j<len(v)]


def key(job):
    return job["bank"]+"-"+job["family"]+"-"+"-".join(map(str,job["levels"]))


def spec(job):
    return dict(family=job["family"],stage=job["stage"],rep=job["rep"],variant="reserve-"+key(job))


def price_panel(job,model,layout,b,n):
    out={}
    for noise in (.5,.25,1.):
        for length in (8,4,16):
            t=make(spec(job),layout,"shift",b,n,steps=length,noise=noise)
            # Independent orientation per new layout, shared across fits and rival policies.
            m=stream(spec(job),"new-matrix",0,"calibration").normal(size=(5,8))
            m/=np.linalg.norm(m,axis=0)
            t["M"]=np.roll(m,1,axis=1) if layout=="roles" else m
            t["inverse"]=np.linalg.solve(t["M"]@t["M"].T+.08*np.eye(5),t["M"])
            keys=[model["joint"],model["rival"],"lookup"] if job["family"]=="A" else [
                "e1k8","e1refit","e2k8","e2refit","e2smooth"]
            results=[]
            for name in keys:
                arm=model["arms"][name]
                result=rollout(t,arm["w"],arm["arm"],arm["environment"],trace=True)
                results.append((result["cost"],result["sensing"]))
            for price in ((.05,.01,.1,.2) if length==8 else (.05,)):
                v=[base+attention*(price/.05-1) for base,attention in results]
                tag=f"h{length}-n{noise}-p{price}"
                if job["family"]=="A":
                    out[tag]=np.stack(v)
                else:
                    out[tag]=np.stack([v[1]-v[0],v[3]-v[2],v[4]-v[2]])
    return out


def overlay_panel(job,model,layout,b,n):
    a,saving,rate=job["levels"]
    gen=tape(spec(job),layout,b)
    alpha,temp=model["alpha"],model["temp"]
    length=a+400
    occ=gen.random((length+3,n))
    choice=gen.random((length+3,n))
    other=gen.integers(0,2,(length+3,n))
    cue=gen.random((length+3,n))<(.12 if layout=="graph" else .03)
    q=np.zeros((4,n,3))
    ii=np.arange(4)[:,None]
    jj=np.arange(n)
    acquired=np.zeros_like(q)
    discovered=np.zeros((4,n),bool)
    use=np.zeros((4,n))
    old=np.zeros((4,n))
    # Rows 0 and 1 reproduce the one-discovery grammar, 2 and 3 permit repeated shortcuts.
    for j in range(length):
        if j==a:
            acquired=q.copy()
        values=q.copy()
        if j>=a:
            for index in (1,3):
                values[index]=np.where(cue[j,:,None],acquired[index],q[index])
        acts=(choice[j,None,:,None]>softmax(values/temp).cumsum(2)).sum(2).clip(0,2)
        if j<a:
            acts=np.where(acts==2,other[j],acts)
            reward=np.where(acts==0,.88,-.12)
        else:
            opportunity=occ[j]<rate
            acts=np.where((acts==2)&~discovered,other[j],acts)
            forced=opportunity&(~discovered|(ii>=2))
            acts=np.where(forced,2,acts)
            discovered|=acts==2
            use+=acts==2
            if j>=length-40:
                old+=acts==0
            reward=.88+saving*(acts==2)
        q[ii,jj,acts]+=alpha*(reward-q[ii,jj,acts])
    out={}
    def expression(v,heat=1.,noise=False):
        p=softmax(v/temp/heat).cumsum(2)
        actions=(choice[length:,None,:,None]>p).sum(3).clip(0,2)
        if noise:
            actions=np.where(occ[length:,None,:]<.25,other[length:,None,:],actions)
        actions=np.where((actions==2)&~discovered,0,actions)
        oldshare=(actions==0).mean(0)
        return oldshare-(actions==1).mean(0),oldshare
    for delay in (0,4,16):
        release=q.copy()
        release[[0,2]]=acquired[[0,2]]+np.exp(-.04*delay)*(q[[0,2]]-acquired[[0,2]])
        sham,pre=expression(release)
        for shock in ("surprise","pressure","noise"):
            perturbed=release.copy()
            if shock=="surprise":
                perturbed+=model["salience"]*(acquired-release)
            result,post=expression(perturbed,3 if shock=="pressure" else 1,shock=="noise")
            delta=result-sham
            for z,label in ((0,"first"),(2,"repeated")):
                out[f"{label}-d{delay}-{shock}"]=np.stack([-delta[z],-delta[z+1],pre[z],post[z],
                    old[z]/40,use[z]/400,discovered[z],.12-saving*use[z]/400])
    return out


def observability(job,model,layout,b,n):
    sd=job["levels"][0]
    out={}
    if job["family"]=="H":
        for eq in (False,True):
            scores=h.run(tape(spec(job),layout,b),n,layout,model["gains"],noise=sd,equal=eq)
            out["equal" if eq else "unequal"]=np.stack([scores["vector"],scores[model["rival"]],scores["limited"]])
    else:
        for hist in (1,4,16):
            for law in ("free","uncertain","none"):
                for pressure in (0.,.25,.5,1.):
                    x,z,y,ok,_=i.prefixes(tape(spec(job),layout,b),n,layout,law,sd/(2+2*sd),pressure,hist)
                    c=nll(softmax(z@np.asarray(model["joint"])),y)
                    r=nll(softmax(x@np.asarray(model["base"])),y)
                    out[f"history{hist}-{law}-{pressure}"]=np.stack([c*ok,r*ok,ok,c,r])
    return out


def structural_score(t,w,arm,env,rotation=0,absent=False):
    d,m=t["M"].shape
    w=np.atleast_2d(w)
    x=np.broadcast_to(t["x"],(len(w),*t["x"].shape))
    y=x+t["eta"][0]
    cost=np.zeros(x.shape[:2])
    cooperation=np.ones_like(cost)
    decay=np.where(np.arange(d)%2==0,.95,.55)
    for j,eps in enumerate(t["eps"]):
        if t["common_cue"]:
            y=y.copy()
            y[:,:,-1]+=.4*(np.where(t["trust"],t["partner"],-t["partner"])+t["cue"][j])
        visible=np.roll(y,rotation,axis=-1) if rotation else y
        msg=send(visible,w,arm[0])
        goal,sensor,_=receive(msg,w,arm,d)
        if rotation:
            goal,sensor=np.roll(goal,-rotation,axis=-1),np.roll(sensor,-rotation,axis=-1)
        u=goal@t["inverse"]
        attempt=.05*(u*u).sum(-1)
        if absent:
            u=u.copy()
            u[:,:,0]=0
        effect=u@t["M"].T
        effort=effect[:,:,-1]
        effect[...,1]*=t["responsive"]&(abs(effect[...,1])>.25)
        nxt=x*decay+effect+eps
        if t["graph"]:
            nxt[:,:,1:]+=.06*x[:,:,:-1]
        x=nxt
        cost+=attempt+.05*(sensor*sensor).mean(2)+.02+8*(x[:,:,0]<-1.25)+(np.maximum(abs(x)-.25,0)**2).sum(2)
        if env==2:
            cost+=t["opportunity"][j]*(t["partner"]-cooperation*effort)**2
            cooperation*=np.exp(-.2*np.maximum(abs(effort)-.6,0))
        noise=t["eta"][j+1].copy()
        noise[:,2]=np.where(t["mode"]==1,noise[:,2]+.5,np.where(t["mode"]==2,noise[:,min(3,d-1)],noise[:,2]))
        y=x+noise*np.exp2(-sensor)
    return cost


def refit(job):
    d,m=job["levels"]
    cfg=spec(job)
    full=job["stage"]=="primary"
    pop,gens,n=(32,24,128) if full else (8,3,40)
    if job["family"]=="A":
        arms=[(f"joint{k}",(2,"joint",k),1) for k in (4,8,16)]
        arms+=[("dense",(2,"dense",12),1),("heads",(2,"heads",20),1),("lookup",(2,"lookup",0),1),
               ("affine",(0,"linear",3),1),("full",(0,"dense",12),1)]
    else:
        arms=[(f"e{e}k{k}",(0,"joint",k),e) for e in (1,2) for k in (1,2,4,7,8,16,32)]
        arms+=[(f"e{e}{name}",(0,name,width),e) for e in (1,2) for name,width in (("dense",20),("heads",24))]
    dev=make(cfg,"source","development",job["rep"],256 if full else 40,d,m)
    fits={}
    for name,arm,env in arms:
        size=dims(arm,d)
        if size>1024:
            raise ValueError("capacity")
        mean=stream(cfg,"initial").normal(0,.38,1024)[:size]
        gen=stream(cfg,"mutation")
        score=np.inf
        for g in range(gens):
            ensure_live()
            t=make(cfg,"source",f"training-{g}",job["rep"],n,d,m)
            candidates=mean+(.28-.18*g/gens)*gen.normal(size=(pop,1024))[:,:size]
            loss=structural_score(t,candidates,arm,env).mean(1)
            mean=candidates[np.argsort(loss,kind="stable")[:pop//4]].mean(0)
            cost=structural_score(dev,mean,arm,env).mean()
            if cost<score:
                score=cost
                fits[name]=dict(w=mean.copy(),arm=arm,env=env,coefficients=size,dev=float(score))
    return fits


def structural_panel(job,model,layout,b,n):
    d,m=job["levels"]
    t=make(spec(job),layout,"held",b,n,d,m)
    out={}
    for rot in (0,1):
        intact=None
        for condition in ("intact","remove","restore"):
            results={k:structural_score(t,v["w"],v["arm"],v["env"],rot,condition=="remove")[0]
                     for k,v in model.items()}
            if condition=="intact":
                intact=results
            if condition=="restore" and any(not np.array_equal(intact[k],v) for k,v in results.items()):
                raise ValueError("restoration")
            if job["family"]=="A":
                selected=pick({k:v["dev"] for k,v in model.items() if k.startswith("joint")})
                rival=pick({k:model[k]["dev"] for k in ("dense","heads")})
                pair=[results[selected],results[rival]]
            else:
                pair=[results[f"e{e}k7"]-results[f"e{e}k8"] for e in (1,2)]
            out[f"rotation{rot}-{condition}"]=np.stack(pair+[results[k] for k in sorted(results)])
    return out


OPERATORS={"R1":price_panel,"R2":overlay_panel,"R5":observability,"R6":structural_panel}
