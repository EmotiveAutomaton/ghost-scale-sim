"""H. Equal action cost, scalar approvals versus measured departures."""
import numpy as np
from .common import stream,tape,pick

DECAY=np.array([.60,.75,.05,.08,.20])


def run(gen,n,layout,gains,noise=.25,equal=False):
    assignment=gen.permutation(5)
    decay=np.full(5,.2) if equal else DECAY[assignment]
    slow=np.argsort(decay,kind="stable")[:2]
    order=gen.permutation(5) if layout=="roles" else np.arange(5)
    x0=gen.normal(0,.65,(n,5))
    innovation=gen.normal(0,.32,(60,n,5))
    eta=gen.normal(0,noise,(60,n,5))
    direction=gen.choice([-1.,1.],(60,n,5))
    out={}
    for name,gain in gains.items():
        x=x0.copy()
        memory=np.zeros_like(x)
        last=np.zeros(n)
        runlength=np.zeros_like(x)
        depth=np.zeros_like(x)
        exposure=np.zeros_like(x)
        failed=np.zeros_like(x,bool)
        first=np.full(x.shape,61)
        energy=np.zeros(n)
        for j in range(60):
            value=(x*x).sum(1)+eta[j,:,0]
            if name in ("scalar","filter","probe"):
                # One scalar and its changes after the reader's own actions.
                if j:
                    gradient=(value-last)[:,None]*previous/(.1+(previous**2).sum(1))[:,None]
                    memory=.65*memory+.35*gradient
                    if name=="filter":
                        memory*=(1-decay)
                estimate=memory
            elif name=="vector":
                estimate=x+eta[j]
            elif name=="limited":
                estimate=memory*(1-decay)
                index=order[j%5]
                estimate[:,index]=x[:,index]+eta[j,:,index]
                memory=estimate
            else:
                estimate=x
            command=np.clip(-gain*estimate,-.55,.55)
            if name in ("scalar","filter","probe"):
                command+=direction[j]*(.18 if name=="probe" else .06)
            if name=="horizon":
                command*=1-decay
            magnitude=np.linalg.norm(command,axis=1,keepdims=True)
            command*=np.minimum(1,.60/np.maximum(magnitude,1e-12))
            energy+=.05*(command**2).sum(1)+.01
            previous=command
            last=value
            new=x*(1-decay)+command+innovation[j]
            if layout=="graph":
                new[:,1:]+=.045*np.tanh(x[:,:-1])
            x=new
            excess=np.maximum(abs(x)-1.25,0)
            depth+=excess
            exposure+=excess>0
            runlength=(runlength+1)*(excess>0)
            failed|=runlength>=3
            first=np.where(failed,np.minimum(first,j+1),first)
        out[name]=failed[:,slow].any(1).astype(float)
        out[name+"_price"]=energy
        if name in ("scalar","vector","limited","filter","probe"):
            for i,j in enumerate(np.argsort(assignment)):
                for metric,array in [("fail",failed),("ever",exposure>0),("duration",exposure),
                                    ("depth",depth/60),("time",first)]:
                    out[f"{name}_{metric}{i}"]=array[:,j]
    return out


def fit(job):
    trials={}
    names=("scalar","filter","probe","vector","limited","full","horizon")
    for gain in (.12,.30,.55):
        dev=run(stream(job,"development"),128,"source",dict.fromkeys(names,gain))
        for name in names:
            trials.setdefault(name,[]).append((float(dev[name].mean()),gain))
    gains={k:min(v)[1] for k,v in trials.items()}
    rival=pick({k:min(trials[k])[0] for k in names[:3]})
    return dict(rival=rival,gains=gains)


def evaluate(job,model,layout,block,n):
    out=run(tape(job,layout,block),n,layout,model["gains"])
    return dict(candidate=out["vector"],rival=out[model["rival"]],**out)
