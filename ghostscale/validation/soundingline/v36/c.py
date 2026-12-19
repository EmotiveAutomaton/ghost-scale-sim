"""C. Randomized long-route acquisition, unattended shortcuts and cloned release."""
import numpy as np
from .common import stream,tape,softmax,pick
from .protocol import ensure_live

ARMS=("overlay","rewrite","forget","recency","context","compete","planner")


def learner(job):
    gen=stream(job,"learner")
    # Separate fits reflect variation in learning rates and exploration temperature.
    alpha=gen.uniform(.12,.22)
    temp=gen.uniform(.026,.043)
    salience=gen.uniform(.25,.8)
    # A calibration task teaches the common reliability of a surprising context cue.
    z=gen.normal(size=512)
    old=gen.random(512)<(1/(1+np.exp(-salience*z)))
    reliability=float(np.clip((z@(old-.5))/(z@z)*4,0,1))
    return dict(alpha=alpha,temp=temp,salience=reliability,
                lengths=[200,400,100] if job["stage"]=="primary" else [20,40,10])


def histories(job,model,layout,block,n,saving=.11,omit=None,shock="surprise",acq=None,delay=0):
    gen=tape(job,layout,block)
    alpha,temp=model["alpha"],model["temp"]
    a,b,r=model["lengths"]
    a=acq or a
    learned=gen.integers(0,2,n)
    # Index 0 is the trained sequence after undoing randomized motor roles for scoring.
    perm=np.stack([learned,1-learned,np.full(n,2)],1)
    if layout=="roles":
        perm=(perm+1)%3
    u=gen.random((a+b+r+10,n))
    alt=gen.integers(0,2,(a+b+r+10,n))
    omission=gen.random((a+b+r+10,n))
    rate=gen.choice([0.,.01,.05,.20],n) if omit is None else np.full(n,omit)
    context=gen.random((a+b+r+10,n))<(.12 if layout=="graph" else .03)
    k=len(ARMS)
    q=np.zeros((k,n,3))
    ai=np.arange(k)[:,None]
    ni=np.arange(n)
    prior=np.zeros_like(q)
    residual=np.zeros_like(q)
    new_habit=np.zeros_like(q)
    discover=np.full((k,n),b+1)
    short=np.zeros((k,n))
    old=np.zeros((k,n))
    late=np.zeros((k,n))
    learned_count=np.zeros((k,n))
    costs=np.zeros((k,n))
    final=np.zeros((k,n))
    def choices(values,draw,temperature):
        p=softmax(values/temperature)
        return np.minimum((draw[None,:,None]>p.cumsum(2)).sum(2),2)
    for t in range(a+b):
        if t%64==0:
            ensure_live()
        if t==a:
            prior=q.copy()
        values=q.copy()
        if t>=a:
            hit=context[t]
            values[0]=prior[0]+residual[0]
            values[4]=np.where(hit[:,None],prior[4],q[4])
            values[5]=prior[5]+new_habit[5]
            values[6]=[.88,.88,.88+saving]
        acts=choices(values,u[t],temp)
        if t<a:
            # The short action is locked during acquisition. No free discovery is credited.
            acts=np.where(acts==2,alt[t],acts)
            learned_count+=acts==0
            reward=np.where(acts==0,.88,-.12)
        else:
            # A zero omission rate makes the direct route inaccessible to unattended policies.
            known=discover<=b
            permitted=known|(omission[t]<rate)
            permitted[-1]=True
            acts=np.where((acts==2)&~permitted,alt[t],acts)
            acts=np.where(~known & permitted,2,acts)
            discover=np.where((acts==2)&~known,t-a+1,discover)
            short+=acts==2
            old+=acts==0
            if t>=a+b-min(40,b):
                late+=acts==0
            reward=.88+saving*(acts==2)
            costs+=1-reward
            costs[-1]+=.025
        observed=q[ai,ni,acts]
        lr=np.full((k,1),alpha)
        lr[3]=.45
        q[ai,ni,acts]+=lr*(reward-observed)
        if t>=a:
            q[2]=.996*q[2]+.004*prior[2]
            idx=acts[0]
            residual[0,ni,idx]+=alpha*(reward[0]-values[0,ni,idx])
            idx=acts[5]
            new_habit[5,ni,idx]+=alpha*(reward[5]-values[5,ni,idx])
    out={}
    # Same histories, same disturbance and opportunity-indexed draws in every clone.
    base=q.copy()
    base[0]=prior[0]+residual[0]
    base[5]=prior[5]+new_habit[5]
    base[6]=[.88,.88,.88+saving]
    def released(mode):
        vals=base.copy()
        strength=model["salience"]
        if mode=="surprise":
            vals[0]=prior[0]+(1-strength)*residual[0]
            vals[4]=(1-strength)*base[4]+strength*prior[4]
        if mode=="lesion":
            vals[0]=prior[0]+.5*residual[0]
        if mode=="memory":
            vals[0]=prior[0]
            vals[4]=prior[4]
            vals[5]=prior[5]
        if mode=="context":
            vals[[0,4]]=prior[[0,4]]
        if mode=="delay":
            vals[0]=prior[0]+np.exp(-.04*delay)*residual[0]
            vals[2]=prior[2]+np.exp(-.04*delay)*(base[2]-prior[2])
        rates=[]
        for h in range(3):
            ix=a+b+h
            moves=choices(vals,u[ix],temp*(3 if mode=="pressure" else 1))
            if mode=="noise":
                moves=np.where(omission[ix]<.25,alt[ix],moves)
            moves=np.where((moves==2)&(discover>b),0,moves)
            rates.append(moves)
        seq=np.array(rates)
        return (seq==0).mean(0),(seq==1).mean(0)
    pre,altpre=released("sham")
    post,altpost=released(shock)
    delta=(post-altpost)-(pre-altpre)
    # Comparator is picked on agreement with pre-shock rates only, never on shock signs.
    for i,name in enumerate(ARMS):
        out[name+"_selective"]=delta[i]
        out[name+"_pre"]=pre[i]
        out[name+"_shock"]=post[i]
    for mode in ("lesion","noise","memory","pressure","context","delay"):
        out[mode+"_old"]=released(mode)[0][0]
    # Return to the original contingency. Track all recovery decisions.
    restored=base.copy()
    for h in range(r):
        move=choices(restored,u[a+b+3+h],temp)
        reward=np.where(move==0,.88,-.12)
        restored[ai,ni,move]+=alpha*(reward-restored[ai,ni,move])
        final+=move==0
    out.update(old=old[0]/b,late=late[0]/min(40,b),shortcut=short[0]/b,
        discovered=discover[0]<=b,first=discover[0],cost=costs[0]/b,trained_motor=perm[:,0],
        acquisition=learned_count[0]/a,acquisition_failure=learned_count[0]<a/2,
        recovery=final[0]/r,omission=rate,adoption_numerator=short[0],
        adoption_denominator=np.maximum(b+1-discover[0],0),trained_alt=altpost[0],sham_alt=altpre[0])
    return out


def evaluate(job,model,layout,block,n):
    out=histories(job,model,layout,block,n)
    sham=histories(job,model,layout,block,n,saving=0.)
    # Pre-event agreement on disjoint acquisition paths, frozen for both held transfers.
    rival=model["rival"]
    return dict(candidate=-out["overlay_selective"],rival=-out[rival+"_selective"],
        sham_equal=sham["overlay_selective"],sham_shortcut=sham["shortcut"],**out)


def fit(job):
    model=learner(job)
    dev=histories(job,model,"development",job["rep"],40 if job["stage"]=="pilot" else 128)
    model["rival"]=pick({a:np.mean(abs(dev[a+"_pre"]-dev["overlay_pre"])) for a in ARMS[1:]})
    return model
