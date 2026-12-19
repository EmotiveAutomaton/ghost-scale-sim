"""F. Selection for future opportunities after unlabelled reciprocal contact."""
import numpy as np
from .common import stream, tape, softmax, pick
from .protocol import ensure_live

ARMS = ("evolve","fixed","neural","search","local","scaffold")
D = 5


def population(gen,n):
    return gen.normal(0,.6,(n,8,D+2))


def scenes(gen,n,layout,public):
    strength = gen.uniform(-1,1,n)
    cue = strength + gen.normal(0,.22,n)
    record = gen.normal(0,.25,n)
    history = gen.uniform(-1,1,n)
    # Who watches, what the audience rewards and whether its information is independent.
    rule = gen.integers(0,3,n)
    audience = gen.random(n) < (.75 if public else 0)
    independent = gen.random(n) < .2
    if layout == "graph":
        cue += .35*history
    x = np.column_stack([cue,history,rule-1,audience,np.ones(n)])
    return x,strength,record,rule,audience,independent


def respond(w, size, x, arm):
    logits = w[:,:,:D]@x.T
    if arm == "neural":
        return np.tanh(np.tanh(logits).transpose(0,2,1) @ w[:,:,D:]/3), None
    active = np.arange(8)[None,:,None] < size[:,None,None]
    probs = softmax(np.where(active,logits,-1e6).transpose(0,2,1))
    return probs@np.tanh(w[:,:,D:]),probs


def payoff(w, size, scene, arm, layout, reverse=False, no_contact=False):
    x, strength, noise, rule, audience, independent = scene
    act, mix = respond(w,size,x,arm)
    effort, withdraw = np.moveaxis(act,-1,0)
    if layout == "roles":
        effort = -effort
    contact = effort*(1-.5*(withdraw+1))
    benefit = 1-(contact-.55*strength)**2
    cost = .03*(effort**2+withdraw**2)
    signal = np.where(rule==0,contact-strength,np.where(rule==1,strength-contact,benefit-.5))
    public = np.where(independent,noise,signal+noise)
    prob = 1/(1+np.exp(-(1 if not reverse else -1)*3*public))
    future = np.where(audience,prob,.5)
    return (0 if no_contact else benefit)+future-cost-.002*size[:,None],mix


def fit(job):
    expanded = job["stage"]=="primary"
    pop, generations, lives = (64,32,32) if expanded else (16,8,8)
    start = population(stream(job,"population"),pop)
    result = {}
    for arm in ARMS:
        w = start.copy()
        size = np.full(pop,8 if arm=="neural" else 4)
        if arm == "scaffold":
            w[:,0,0],w[:,0,D],w[:,1,0],w[:,1,D] = 1.,.5,-1.,-.5
        gen = stream(job,"mutation")
        for t in range(generations):
            ensure_live()
            scene = scenes(stream(job,f"training-{t}"),lives,"source", t>=generations//2)
            reward, mix = payoff(w,size,scene,arm,"source")
            rank = np.argsort(-reward.mean(1),kind="stable")
            if t+1 == generations//2:
                top = rank[0]
                current = dict(w=w[top].copy(),size=int(size[top]),
                               mixed=0. if mix is None else float((mix[top].max(1)<.9).mean()))
            if t+1 == generations:
                current.update(end=w[rank[0]].copy(),end_size=int(size[rank[0]]))
                break
            parents = np.tile(rank[:pop//4],4)
            delta = gen.normal(0,.12,w.shape)
            if arm == "search":
                w = population(gen,pop)
                continue
            if arm == "local":
                parents = np.repeat(rank[:pop//4],4)
                delta *= .35
            w, size = w[parents].copy(),size[parents].copy()
            w[pop//4:] += delta[pop//4:]
            if arm in ("evolve","scaffold"):
                op = stream(job,f"structure-{t}")
                for i in range(pop//4,pop):
                    j = op.integers(size[i])
                    change = op.integers(5)
                    if change in (0,1) and size[i]<8:
                        w[i,size[i]] = w[i,j]+(delta[i,j] if change else 0.)
                        size[i] += 1
                    elif change in (2,3) and size[i]>1:
                        last = size[i]-1
                        if j == last:
                            j = 0
                        if change == 2:
                            w[i,j] = (w[i,j]+w[i,last])/2
                        size[i] -= 1
        result[arm] = current
    dev = scenes(stream(job,"development"),512,"source",True)
    losses = {k:-payoff(v["w"][None],np.array([v["size"]]),dev,k,"source")[0].mean()
              for k,v in result.items() if k in ("fixed","neural","local","search")}
    return dict(arms=result,rival=pick(losses),schedule=[pop,generations,lives])


def evaluate(job,model,layout,block,n):
    scene = scenes(tape(job,layout,block),n,layout,True)
    out = {}
    for k,v in model["arms"].items():
        w = np.array(v["w"])[None]
        size = np.array([v["size"]])
        def cost(wt=w,s=size,**kw):
            return -payoff(wt,s,scene,k,layout,**kw)[0][0]
        out[k] = cost()
        out[k+"_adapted"] = cost(np.array(v["end"])[None],np.array([v["end_size"]]))
        if k == "evolve":
            out.update(reverse=cost(reverse=True),removed_contact=cost(no_contact=True),
                       delete_last=cost(s=np.maximum(1,size-1)),restore=cost())
    return dict(candidate=out["evolve"],rival=out[model["rival"]],**out)
