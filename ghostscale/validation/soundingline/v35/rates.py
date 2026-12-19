"""Matched-rate transmission from a noisy history to a continuous actuator."""
import numpy as np

from . import world
from .stats import rng

MODES=("discrete","smooth","sparse")
K=16
GRID=np.linspace(-3.,3.,K)
ALPHAS=(0.,.001,.01,.1,1.)


def information(prob):
    marginal=prob.mean(0)
    return float(np.mean(np.sum(prob*np.log2(np.maximum(prob,1.e-300)/np.maximum(marginal,1.e-300)),axis=1)))


def channel(s,target):
    """The density in bin k is constant. Its conditional within-bin law is uniform."""
    if target==0:
        return np.full((len(s),K),1./K),0.
    dist=(s[:,None]-GRID)**2
    dist-=dist.min(1,keepdims=True)
    lo,hi=0.,256.
    for _ in range(27):
        beta=(lo+hi)/2
        p=np.exp(-beta*dist)
        p/=p.sum(1,keepdims=True)
        bits=information(p)
        if bits<target:
            lo=beta
        else:
            hi=beta
    if abs(bits-target)>.0001:
        raise ValueError("requested rate lacks support")
    return p,bits


def message(prob,u):
    idx=np.minimum((prob.cumsum(1)<u[:,0:1]).sum(1),K-1)
    return idx+u[:,1]-.5


def basis(z,mode):
    pos=np.clip(z,0,K-1-1.e-10)
    j=pos.astype(int)
    frac=pos-j
    # Same two knots and arithmetic in all three models.
    speed={"smooth":1., "discrete":0., "sparse":2.}[mode]
    soft=np.clip((frac-.5)*speed+.5,0,1)
    hard=(frac>=.5).astype(float)
    mix=float(mode=="discrete")
    weight=hard*mix+soft*(1-mix)
    v=np.zeros((len(z),K))
    v[np.arange(len(z)),j]=1-weight
    v[np.arange(len(z)),j+1]=weight
    return v


def ridge(x,y):
    return np.linalg.solve(x.T@x+.01*np.eye(x.shape[1]),x.T@y)


def candidates(y):
    rough=.8*y
    force=-np.sign(rough)*np.maximum(abs(rough)-.25,0)
    return force[:,None,:]*np.array([0.,.35,.70,1.,1.5])[None,:,None]


def training(f,phase,rep,bio,history=False):
    n=480 if phase=="pilot" else 2400
    t=world.make(f,"train-"+phase,"train",n,rep=rep)
    y=t.initial+t.sensor[0]
    features=y
    if history:
        previous=t.initial+t.sensor[1]
        features=.75*y+.25*previous
    acts=candidates(features)
    a=world.transition_matrix(5,bio,"train")
    inverse=np.linalg.pinv(t.motor)
    u=acts@inverse.T
    loss=np.zeros((n,5))
    for allowed in (True,False):
        loss+=.5*world.step((.8*features)[:,None,:],u,a,t.motor,0.,allowed,bio)[1]
    action=acts[np.arange(n),loss.argmin(1)]
    yx=np.column_stack((features,np.ones(n)))
    direct=ridge(np.column_stack((yx,features**2)),loss)
    shared=ridge(yx,action)
    axis=np.linalg.svd(action-action.mean(0),full_matrices=False)[2][0]
    w=shared@axis
    w/=max(1.e-8,(yx@w).std())
    return dict(features=yx,teacher=action,linear=shared,direct=direct,project=w,
                constant=action.mean(0),draw=t.choice[0])


def train_decoders(fit,target):
    p,_=channel(fit["features"]@fit["project"],target)
    z=message(p,fit["draw"])
    return {m:ridge(basis(z,m),fit["teacher"]) for m in MODES}


def rollout(t,bio,fit,mode,target=0.,decoder=None,history=False,intervention="unchanged"):
    inverse=np.linalg.pinv(t.motor)
    attained=[]
    records=[]
    state=None
    def select(y,j,uniform):
        nonlocal state
        if history:
            if state is None:
                state=y.copy()
            if j==4:
                if intervention=="reset":
                    state=np.zeros_like(state)
                elif intervention=="swap":
                    state=np.roll(state,1,axis=0)
            y=.75*y+.25*state
            state=y.copy()
        h=np.column_stack((y,np.ones(len(y))))
        if mode=="zero":
            command=np.zeros_like(y)
        elif mode=="one":
            command=np.broadcast_to(fit["constant"],y.shape)
        elif mode=="linear":
            command=h@fit["linear"]
        elif mode=="direct":
            action=(np.column_stack((h,y*y))@fit["direct"]).argmin(1)
            command=candidates(y)[np.arange(len(y)),action]
        else:
            p,bits=channel(h@fit["project"],target)
            z=message(p,uniform)
            phi=basis(z,mode)
            command=phi@decoder
            attained.append(bits)
            records.append(np.floor(z+.5).astype(int))
        return command@inverse.T
    result=world.roll(t,bio,select)
    if records:
        idx=np.stack(records)
        result["message_switches"]=(idx[1:]!=idx[:-1]).sum(0)
    return result, attained


def controls():
    out=world.controls()
    x=np.tile(GRID,10)
    p,rate=channel(x,1.)
    assert abs(information(np.eye(4))-2)<1e-10
    assert information(np.ones((20,4))*.25)==0 and abs(rate-1)<.0001
    assert (basis(x,"discrete").sum(1)==1).all()
    assert np.max(abs(basis(x,"smooth").sum(1)-1))<1e-12
    assert not np.allclose(basis(x,"discrete"),basis(x,"smooth"))
    try:
        channel(np.zeros(40),1.)
    except ValueError:
        out.update(zero_information=True,positive_rate=rate,impossible_rate_rejected=True)
        return out
    raise AssertionError("constant signal acquired information")


def compare(f,phase,history=False):
    from .stats import dimensions,crossed
    ns,nb,w=dimensions(phase)
    n=nb*w
    grid=(.5,1.,1.5) if f=="D" else (1.,)
    results=[]
    contrasts=[]
    sharing=[]
    for graph in ("topology","roles"):
        tape=world.make(f,phase,graph,n)
        diffs=[]
        for bio in (False,True):
            estimates={}
            rates={}
            for rep in range(ns):
                fit=training(f,phase,rep,bio,history)
                for key in ("zero","one","linear","direct"):
                    res,_=rollout(tape,bio,fit,key,history=history)
                    estimates.setdefault(key,[]).append(res)
                for target in grid:
                    decoders=train_decoders(fit,target)
                    for mode in MODES:
                        key=f"{mode}-{target:g}"
                        res,bits=rollout(tape,bio,fit,mode,target,decoders[mode],history)
                        estimates.setdefault(key,[]).append(res)
                        rates.setdefault(key,[]).append(bits)
            vals={k:np.stack([row["cost"] for row in group]) for k,group in estimates.items()}
            score={k:{name:float(np.mean([r[name] for r in group])) for name in group[0]}
                   for k,group in estimates.items()}
            diff=vals["smooth-1"]-vals["discrete-1"]
            diffs.append(diff)
            results.append(dict(world=world.NAMES[int(bio)],held=graph,means=score,
                                rates=rates,gain=crossed(diff,f,phase,graph+str(bio)),
                                paired_scales={str(r):crossed(vals[f"smooth-{r:g}"]-vals[f"discrete-{r:g}"],
                                                             f,phase,graph+str(bio)+str(r)) for r in grid},
                                opportunity=float(np.mean(tape.initial[:,0]<-1.25))))
        contrasts.append(dict(held=graph,contrast=crossed(diffs[1]-diffs[0],f,phase,graph+"interaction")))
    return results,contrasts


def verify(z):
    from .stats import check_crossed
    assert len(z["results"])==4
    error=0.
    for row in z["results"]:
        check_crossed(row["gain"])
        means=row["means"]
        assert abs(means["smooth-1"]["cost"]-means["discrete-1"]["cost"]-row["gain"]["mean"])<1e-10
        for key,v in row["rates"].items():
            target=float(key.split("-")[1])
            error=max(error,float(np.max(abs(np.asarray(v)-target))))
            assert np.asarray(v).shape==(row["gain"]["train_seeds"],8)
        for v in row["paired_scales"].values():
            check_crossed(v)
    assert error<.0001
    for j,r in enumerate(z["contrasts"]):
        check_crossed(r["contrast"])
        assert abs(z["results"][2*j+1]["gain"]["mean"]-z["results"][2*j]["gain"]["mean"]
                   -r["contrast"]["mean"])<1e-10
    return dict(rate_max_error=error,interaction_reconstructed=True,identical_decoder_width=K)


def report(results,contrasts):
    out=["## Paired physical comparison", "",
         "The table gives cumulative free cost over eight decisions at one transmitted bit per step. "
         "Positive gain favors the discrete decoder. Brackets are 95% crossed bootstrap intervals. "
         "The unseen topology and actuator layout are scored separately.", "",
         "| Physics | Held structure | Zero | Linear | Direct | Discrete | Smooth | Sparse | Smooth less discrete |",
         "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in results:
        values=" | ".join(f"{r['means'][k]['cost']:.4f}" for k in
                          ("zero","linear","direct","discrete-1","smooth-1","sparse-1"))
        g=r["gain"]
        out.append(f"| {r['world']} | {r['held']} | {values} | {g['mean']:.5f} "
                   f"[{g['interval'][0]:.5f}, {g['interval'][1]:.5f}] |")
    for row in contrasts:
        c=row["contrast"]
        out.extend(["",f"The extra discrete advantage under the barrier and hidden regime on {row['held']} was "
                    f"{c['mean']:.5f} [{c['interval'][0]:.5f}, {c['interval'][1]:.5f}]."])
    out.extend(["","The encoder uses unlabeled batch normalization. Each step matches empirical information "
                "and uses the same decoder dimensions and operation schedule. A smooth interpolant and a "
                "piecewise constant readout share an observation channel. No wall-time advantage or recovered "
                "procedure count follows. See the cells for rates, residuals and switching."])
    return out
