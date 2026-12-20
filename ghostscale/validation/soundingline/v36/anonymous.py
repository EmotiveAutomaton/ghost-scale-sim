"""V36 anonymous intervention profiles. No named examples or target labels."""
from itertools import product
import numpy as np

from . import codec, f, fit, world
from .protocol import digest, encode, ensure_live
from .common import softmax

PLANTED=("separate","correlated","many")
RIVALS=("noise","curve","rotated","duplicate","dependent")
CASES=PLANTED+RIVALS
ARMS=("B1-joint","B1-dense","B2-joint","B2-dense","F-evolve","F-neural")
STATS=("intact","ablated","restored","random_on_support","ablated_on_support","eligible",
       "immediate","immediate_ablated","immediate_random_on_support","immediate_ablated_on_support",
       "norm","feasible_draws","reversed","reversed_ablated","reversed_random_on_support")


def require(ok,message):
    if not ok:
        raise ValueError(message)


def stream(*address):
    # New, indexed generators are disjoint from V36's earlier 32-bit generator keys.
    seed=int(digest(encode(["V36","anonymous1",*address]))[:32],16) | (1<<128)
    return np.random.default_rng(seed)


def normalized(effects):
    a=np.asarray(effects,float)
    require(a.ndim==3 and min(a.shape)>0 and np.isfinite(a).all(),"invalid profile")
    a=a.reshape(len(a),-1)
    norm=np.linalg.norm(a,axis=1)
    return a/np.maximum(1e-12,norm[:,None]),norm


def match(left,right,active_left,active_right,threshold=.70,floor=.01):
    """Mutual nearest neighbours, including an explicit unmatched outcome."""
    x,nx=normalized(left)
    y,ny=normalized(right)
    p,q=np.asarray(active_left),np.asarray(active_right)
    require(x.shape[1]==y.shape[1] and p.shape==nx.shape and q.shape==ny.shape
            and np.isfinite(p).all() and np.isfinite(q).all(),"incompatible profiles")
    a=(nx>1e-12)&(p>floor)
    b=(ny>1e-12)&(q>floor)
    sims=np.where(a[:,None]&b[None,:],x@y.T,-2.)
    pairs=[]
    for i,j in enumerate(sims.argmax(1)):
        value=sims[i,j]
        if value<threshold or sims[:,j].argmax()!=i:
            continue
        challenger=max(np.delete(sims[i],j).max(initial=-2.),np.delete(sims[:,j],i).max(initial=-2.))
        if value-challenger>=.10:
            pairs.append([i,int(j)])
    return pairs


def profile_summary(a,activity):
    x,n=normalized(a)
    def distinct(floor,ceiling):
        eligible=(np.asarray(activity)>floor)&(n>1e-12)
        cos=x[eligible]@x[eligible].T
        return dict(active=int(eligible.sum()),pairs_below=int(np.triu(cos<ceiling,1).sum()))
    return {f"{floor}-{c}":distinct(floor,c) for floor,c in product((.005,.01,.02),(.5,.7,.9))}


def locked_similarity(left,right,pairs):
    x,l=normalized(left)
    y,r=normalized(right)
    return [float(x[i]@y[j]) if min(l[i],r[j])>1e-12 else None for i,j in pairs]


def full_rank(effects):
    x,n=normalized(effects)
    values=np.linalg.svd(x,compute_uv=False)
    return bool((n>1e-12).all() and len(values)==len(x) and values[-1]>.05*values[0])


def challenge(case,stage,rep,n=128):
    """The same matching and rejection rules apply to planted and rival systems."""
    require(case in CASES and n>=8,"invalid challenge")
    g=stream("calibration",case,stage,rep)
    k=3 if case in ("many","dependent") else 4
    output=np.linalg.qr(g.normal(size=(6,6)))[0][:k]
    perm=g.permutation(k)
    mix=[np.linalg.qr(g.normal(size=(k,k)))[0] for _ in range(2)]
    target=sorted([[int(i),j] for j,i in enumerate(perm)])
    def sample():
        x=g.normal(size=(n,6))
        def effects(side):
            if case=="noise":
                return g.normal(size=(k,n,6))
            if case in ("curve","rotated"):
                phi=np.pi*np.tanh(x[:,0])
                u=(np.stack([np.sin(phi),np.cos(phi),np.sin(2*phi),np.cos(2*phi)],1)
                   if case=="curve" else x[:,:k])
                # Different factorizations have exactly the same summed map.
                h=u@mix[side]
                return h.T[:,:,None]*(mix[side].T@output)[:,None,:]
            if case=="many":
                activity=np.maximum(x[:,:3],x[:,3:])
            elif case=="correlated":
                activity=.85*x[:,4:5]+.35*x[:,:k]
            else:
                activity=x[:,:k]
            z=(1/(1+np.exp(-activity))).T[:,:,None]*output[:,None,:]
            z=z+.015*g.normal(size=z.shape)
            if case=="duplicate":
                z[3]=z[2]
                z[1]=z[0]
            if case=="dependent":
                z[2]=z[0]+z[1]
            return z
        a,b=effects(0),effects(1)[perm]
        if case in ("curve","rotated"):
            require(np.allclose(a.sum(0),b.sum(0),atol=1e-10,rtol=0),"unequal continuous controls")
        return a,b
    left,right=sample()
    pairs=match(left,right,np.ones(k)/k,np.ones(k)/k)
    rank=full_rank(left) and full_rank(right)
    held=[sample(),sample()]
    def stable(width):
        values=[locked_similarity(a[:,:,:width],b[:,:,:width],pairs) for a,b in held]
        return sum(all(v is not None and v>=.70 for v in pair) for pair in zip(*values))
    kept=stable(6)
    coarse=stable(1)
    claim=rank and len(pairs)==kept==k
    return dict(id=rep,k=k,pairs=pairs,rank=rank,stable=kept,coarse=coarse,
                complete=claim,correct=bool(claim and pairs==target) if case in PLANTED else None,
                coarse_complete=bool(rank and len(pairs)==coarse==k),
                coarse_correct=bool(rank and coarse==k and pairs==target) if case in PLANTED else None)


def scenes(stage,layout,block,n):
    # Share nuisance tapes across units, families of B policies and independent fits.
    return f.scenes(stream("interaction",stage,layout,block),n,layout,True)


def tape(stage,layout,block,n):
    return world.make(dict(family="B",stage=stage,variant="anonymous1",rep=0),
                      layout,"frozen-intervention",block,n)


def first_input(t,env):
    y=world.observe(t,t["x"],0.,0,env)
    y[:,4]+=.4*(np.where(t["trust"],t["partner"],-t["partner"])+t["cue"][0])
    return y


def b_profiles(model,x):
    w=np.asarray(model["w"],float)
    arm=model["arm"]
    bits,kind,k=arm
    require(bits==0 and kind in ("joint","dense"),"unsupported B arm")
    force,s,mix=codec.receive(x[None],w[None],arm)
    base=np.concatenate([force[0]/.85,2*s[0]-1],1)
    h=x@w[:6*k].reshape(6,k)[:5]+w[:6*k].reshape(6,k)[-1]
    table=w[6*k:16*k].reshape(k,10)
    if kind=="joint":
        z=mix[0]
        activity=z.mean(0)
        weights=np.broadcast_to(z,(k,*z.shape)).copy()
        weights[np.arange(k),:,np.arange(k)]=0.
        weights/=np.maximum(weights.sum(-1,keepdims=True),1e-12)
        removed=np.tanh(weights@table)
    else:
        require(len(w)==16*k+10,"dense shape")
        z=np.tanh(h)
        activity=np.abs(z).mean(0)
        activity=activity/max(activity.sum(),1e-12)
        raw=z@table+w[16*k:]
        removed=np.tanh(raw[None]-z.T[:,:,None]*table[:,None,:])
    return base,base[None]-removed,activity


def f_profiles(model,arm,x):
    k=model["size"]
    w=np.asarray(model["w"])[None]
    base,prob=f.respond(w,np.array([k]),x,arm)
    base=base[0]
    if arm=="neural":
        z=np.tanh(x@w[0,:,:5].T)
        activity=np.abs(z).mean(0)
        activity=activity/max(activity.sum(),1e-12)
        removed=np.tanh((z@w[0,:,5:]-z.T[:,:,None]*w[0,:,None,5:])/3)
    else:
        z=prob[0,:,:k]
        activity=z.mean(0)
        weights=np.broadcast_to(z,(k,*z.shape)).copy()
        weights[np.arange(k),:,np.arange(k)]=0.
        weights/=np.maximum(weights.sum(-1,keepdims=True),1e-12)
        removed=weights@np.tanh(w[0,:k,5:])
    return base,base[None]-removed,activity


def profiles(arm,models,stage,layout,b,n):
    stem,kind=arm.split("-")
    if stem.startswith("B"):
        t=tape(stage,layout,b,n)
        x=first_input(t,int(stem[1]))
        return t,[b_profiles(m,x) for m in models]
    t=scenes(stage,layout,b,n)
    return t,[f_profiles(m,kind,t[0]) for m in models]


def develop(arm,models,stage,n=256):
    _,((_,a,p),(_,b,q))=profiles(arm,models,stage,"source",0,n)
    pairs=match(a,b,p,q)
    energy=(b*b).sum(2).mean(1)
    eligible=np.flatnonzero((q>.01)&(energy>1e-24))
    winner=int(eligible[energy[eligible].argmax()]) if len(eligible) else None
    return dict(pairs=pairs,selected=winner,activity=[p.tolist(),q.tolist()],
                effects=[digest(encode(v)) for v in (a,b)],energy=energy.tolist(),
                diagnostics=[profile_summary(a,p),profile_summary(b,q)],
                matches={f"{level}-{threshold}":len(match(a,b,p,q,threshold,level))
                         for level,threshold in product((.005,.01,.02),(.5,.7,.9))})


def random_controls(base,delta,g):
    n,d=base.shape
    norm=np.linalg.norm(delta,axis=1)
    u=g.normal(size=(256,n,d))
    perturb=u/np.linalg.norm(u,axis=2,keepdims=True)*norm[None,:,None]
    raw=base[None]+perturb
    ok=(np.abs(raw)<=1.).all(2)&(norm>1e-12)
    # Retain the first feasible directions, with genuine missing support.
    chosen=np.argsort(~ok,axis=0,kind="stable")[:32]
    valid=ok[chosen,np.arange(n)]
    draws=raw[chosen,np.arange(n)]
    draws=np.where(valid[:,:,None],draws,base[None])
    lengths=np.linalg.norm(draws-base[None],axis=2)
    require(np.max(abs(lengths-valid*norm[None]))<1e-10,"unequal intervention length")
    return draws,valid,norm

def b_cost(t,m,env,initial):
    """Replay the original policy from decision two, with changed physical history."""
    w=np.asarray(m["w"])[None]
    x=np.broadcast_to(t["x"],(*initial.shape[:2],5))
    cost=np.zeros(initial.shape[:2])
    coop=np.ones_like(cost)
    for j in range(len(t["eps"])):
        if not j:
            force=.85*initial[:,:,:5]
            sensor=.5+.5*initial[:,:,5:]
        else:
            y=world.observe(t,x,sensor,j,env)
            y[:,:,4]+=.4*(np.where(t["trust"],t["partner"],-t["partner"])+t["cue"][j])
            force,sensor,_=codec.receive(y,w,m["arm"])
        u=force@t["inverse"]
        x,step=world.physical(x,u,t["M"],t["eps"][j],t["responsive"],env,t["graph"])
        if env==2:
            effort=u@t["M"][4]
            step+=t["opportunity"][j]*(t["partner"]-coop*effort)**2
            coop*=np.exp(-.2*np.maximum(abs(effort)-.6,0))
        cost+=step+.05*(sensor*sensor).mean(-1)
        if not j:
            first=cost.copy()
    reference=fit.rollout(t,m["w"],m["arm"],env)[0]
    require(np.max(abs(reference-cost[0]))<1e-10,"B scorer disagreement")
    return cost,first


def f_cost(t,m,kind,layout,initial):
    _,strength,noise,rule,audience,independent=t
    effort,withdraw=np.moveaxis(initial,-1,0)
    if layout=="roles":
        effort=-effort
    contact=effort*(1-.5*(withdraw+1))
    benefit=1-(contact-.55*strength)**2
    cost=.03*(effort**2+withdraw**2)+.002*m["size"]-benefit
    signal=np.where(rule==0,contact-strength,np.where(rule==1,strength-contact,benefit-.5))
    public=np.where(independent,noise,signal+noise)
    rev=[]
    for reverse in (False,True):
        prob=1/(1+np.exp((3 if reverse else -3)*public))
        loss=cost-np.where(audience,prob,.5)
        ref=-f.payoff(np.asarray(m["w"])[None],np.array([m["size"]]),t,kind,layout,reverse=reverse)[0][0]
        require(np.max(abs(loss[0]-ref))<1e-10,"F scorer disagreement")
        rev.append(loss)
    return rev


def intervention(arm,models,locked,stage,layout,b,n):
    stem,kind=arm.split("-")
    m=models[1]
    t,((_,left,_),(base,right,_))=profiles(arm,models,stage,layout,b,n)
    held=locked_similarity(left,right,locked["pairs"])
    j=locked["selected"]
    effect=right[j] if j is not None else np.zeros_like(base)
    draws,good,norm=random_controls(base,effect,stream("directions",stem[0],stage,layout,b))
    count=good.sum(0)
    support=count>0
    if stem.startswith("B"):
        restored=b_profiles(m,first_input(t,int(stem[1])))[0]
    else:
        restored=f_profiles(m,kind,t[0])[0]
    initial=np.concatenate([base[None],(base-effect)[None],restored[None],draws])
    require(np.isfinite(initial).all() and np.max(np.abs(initial))<=1+1e-12,"illegal output")
    if stem.startswith("B"):
        loss,first=b_cost(t,m,int(stem[1]),initial)
        reverse=np.zeros_like(loss)  # No audience-reversal comparison in B.
    else:
        loss,reverse=f_cost(t,m,kind,layout,initial)
        first=loss
    require(np.array_equal(loss[0],loss[2]) and np.array_equal(reverse[0],reverse[2]),"failed restoration")
    avg=lambda z:(z[3:]*good).sum(0)/np.maximum(count,1)
    traces=np.stack([loss[0],loss[1],loss[2],avg(loss),loss[1]*support,support,first[0],first[1],
                     avg(first),first[1]*support,norm,count,reverse[0],reverse[1],avg(reverse)])
    require(traces.shape==(len(STATS),n) and np.isfinite(traces).all(),"invalid paired panel")
    return dict(transfer=layout,block=b,n=n,held=held,means=traces.mean(1),trace=traces)


def gates():
    # Fixed excluded controls. The tests decide whether these recorded outcomes pass.
    x=np.eye(4)[:,:,None]
    uniform=np.full(4,.25)
    order=np.array([2,0,3,1])
    answer=match(x,x[order],uniform,uniform)
    inert=match(x,np.zeros_like(x),uniform,uniform)
    aliases=match(np.repeat(x[:2],2,axis=0),np.repeat(x[:2],2,axis=0),uniform,uniform)
    return dict(positive=answer==[[0,1],[1,3],[2,0],[3,2]],empty=inert==[],duplicate=aliases==[])
