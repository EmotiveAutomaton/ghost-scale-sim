"""Cost-only evolution strategies, shared starts, tapes and fresh selection."""
import numpy as np
from .codec import dims,send,receive,entropy
from .common import stream
from .world import make,physical,observe
from .protocol import ensure_live


def rollout(t, w, arm, env, *, price=.05, eta_penalty=0., trace=False, disable=None,
            obstruction=False, freeze=None, cap=False, sensing="online"):
    bits,kind,k = arm
    w = np.atleast_2d(w)
    p,n,d = len(w),*t["x"].shape
    x = np.broadcast_to(t["x"],(p,n,d))
    y = observe(t,x,0.,0,env)
    total = np.zeros((p,n))
    energy = total.copy()
    attention = total.copy()
    penalty = total.copy()
    shortfall = total.copy()
    coop = np.ones((p,n))
    first, saved, ids, usage = None, [], [], []
    loc = len(t["eps"])
    for j in range(loc):
        if env==2 or (env==1 and t.get("common_cue",False)):
            y = y.copy()
            y[:,:,4] += .4*(np.where(t["trust"],t["partner"],-t["partner"])+t["cue"][j])
        msg = send(y,w,bits)
        force,s,mix = receive(msg,w,arm,d,disable)
        if sensing == "fixed":
            s = np.zeros_like(s)
        if j == 0:
            precommit = s.copy()
        if sensing.startswith("pre"):
            s = precommit
        if freeze=="sensor":
            s = np.zeros_like(s)
        if freeze=="motor":
            force = np.zeros_like(force)
        u = force@t["inverse"]
        motor = .05*(u*u).sum(-1)
        sensor = price*(s*s).mean(-1)*(j==0 if sensing=="pre_once" else 1)
        if cap:
            ratio = np.sqrt(np.clip((20-energy-attention)/np.maximum(motor+sensor,1e-16),0,1))
            u = u*ratio[...,None]
            s = s*ratio[...,None]
            motor *= ratio**2
            sensor *= ratio**2
        energy += motor
        attention += sensor
        new,c = physical(x,u,t["M"],t["eps"][j],t["responsive"],env,t["graph"])
        if env==2:
            effort = (u@t["M"][4])
            c += t["opportunity"][j]*(t["partner"]-coop*effort)**2
            coop *= np.exp(-.2*np.maximum(abs(effort)-.6,0))
        if mix is not None:
            if eta_penalty:
                penalty -= (mix*np.log(mix.clip(1e-15))).sum(-1)*eta_penalty
            if trace:
                usage.append(mix.mean((0,1)))
        total += c+sensor
        if j == 0:
            first = total.copy()
        if trace:
            if bits:
                ids.append((msg>0)@(2**np.arange(bits)))
            saved.append([float(force[0,0,0]),float((u[0,0]@t["M"][0])),
                          float(s[0,0,0]),float(new[0,0,0])])
        shortfall += np.maximum(abs(new)-.25,0).sum(-1)
        x = new
        y = observe(t,x,s,j+1,env)
        if obstruction and j == 1:
            y = y.copy()
            y[...,0] = 0.
    if not trace:
        return total+penalty
    info = dict(cost=total[0],energy=energy[0],sensing=attention[0],first=first[0],
                residual=shortfall[0],trajectory=saved)
    if ids:
        arr = np.array(ids,dtype=int)
        h,count = entropy(arr)
        conditional = entropy(arr[1:]+2**bits*arr[:-1])[0]-entropy(arr[:-1])[0]
        info.update(bits=h,occupied=count,conditional=conditional)
    if usage:
        info["usage"] = np.mean(usage,axis=0)
    return info


def train(job,arm,env,penalty=0.,method="es"):
    size = dims(arm)
    if size> (1024 if job["family"]=="B" else 256):
        raise ValueError("coefficient ceiling exceeded")
    length = {"pilot":(8,3,40),"screen":(16,8,64),"primary":(32,24,128)}[job["stage"]]
    pop,gens,lives = length
    init = stream(job,"initialization")
    mean = init.normal(0,.38,1024)[:size]
    mutation = stream(job,"perturbation")
    best, score = None,np.inf
    dev = make(job,"source","dev",job["rep"],40 if job["stage"]=="pilot" else 256)
    for g in range(gens):
        ensure_live()
        tape = make(job,"source",f"training-{g}",job["rep"],lives)
        z = mutation.normal(size=(pop,1024))[:,:size]
        candidates = (mean+(.28-.18*g/gens)*z if method=="es" else .45*z)
        losses = rollout(tape,candidates,arm,env,eta_penalty=penalty).mean(1)
        elite = candidates[np.argsort(losses,kind="stable")[:pop//4]]
        mean = elite.mean(0) if method=="es" else elite[0]
        cost = float(rollout(dev,mean,arm,env,eta_penalty=penalty).mean())
        if cost < score:
            best,score = mean.copy(),cost
    return dict(w=best,arm=arm,dev=score,coefficients=size,environment=env,penalty=penalty,
                optimizer=method,schedule=length)


def test(t, record, env=None, **kw):
    return rollout(t,record["w"],record["arm"],record["environment"] if env is None else env,**kw)[0]
