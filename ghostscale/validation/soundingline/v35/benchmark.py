"""Complete the registered four-way search from identical starts and envelopes."""
from hashlib import sha256
from time import monotonic

import numpy as np

from . import persistence as base, world, stats

LABELS = ("hard","smooth","overlap","neural")


def route(z,theta,mem,mode,keep):
    offset = z[:,:,None]-theta[:,None,5:9]
    scale = np.exp(theta[:,None,9:10].clip(-2,4))
    feedback = theta[:,None,10:11].clip(-3,6)*mem*float(keep)
    logits = -scale*offset**2+feedback
    soft = np.exp(logits-logits.max(2,keepdims=True))
    soft /= soft.sum(2,keepdims=True)
    hard = np.eye(4)[logits.argmax(2)]
    top = np.argsort(logits,axis=2)[:,:,-2:]
    sparse = soft*np.eye(4)[top].sum(2)
    sparse /= sparse.sum(2,keepdims=True)
    neural = np.tanh(np.sqrt(scale)*offset+feedback)
    return sum(float(mode==name)*r for name,r in zip(LABELS,(hard,soft,sparse,neural)))


def rollout(t,theta,bio,mode,keep,audit=False):
    m,n = len(theta),len(t.initial)
    x = np.broadcast_to(t.initial,(m,n,5))
    state = np.zeros((m,n,4))
    a = world.transition_matrix(5,bio,t.graph)
    inv = np.linalg.pinv(t.motor)
    table = theta[:,11:].reshape(m,4,5)
    totals = np.zeros((m,n))
    prefixes = []
    usage = np.zeros((m,4))
    moves = hits = 0.
    for step,(obs,eps,choice) in enumerate(zip(t.sensor,t.innovation,t.choice),1):
        z = base.transmit(((x+obs)*theta[:,None,:5]).sum(2),choice)
        state = route(z,theta,state,mode,keep)
        u = (state@table)@inv.T
        x,c,hazard = world.step(x,u,a,t.motor,eps,t.reversible,bio)
        totals += c
        if audit:
            pick = state.argmax(2)
            if step>1:
                moves += (pick!=last).mean()
            last = pick
            usage += np.eye(4)[pick].mean(1)
            hits += (hazard>0).mean()
            if step in (4,8,16):
                prefixes.append(totals.copy())
    if audit:
        return np.stack(prefixes), dict(dominant=usage.mean(0)/len(t.sensor),switches=moves,
                                      barrier_steps=hits,residual=world.distance(x).mean())
    return totals.mean(1)


def fit(phase,rep,bio,mode,keep):
    count,gens,n = (8,3,40) if phase=="pilot" else (32,24,128)
    theta = base.population("rivals-"+phase,rep,count)
    g = stats.rng("rivals",phase,"train","mutation",rep)
    scale = np.array([.18]*5+[.09]*4+[.35,.45]+[.065]*20)
    for k in range(gens):
        t = world.make("rivals","fit-"+phase,"train",n,rep=rep*100+k)
        costs = rollout(t,theta,bio,mode,keep)
        if k+1<gens:
            theta = np.tile(theta[costs.argsort()[:count//4]],(4,1))
            theta[count//4:] += g.normal(size=(3*count//4,31))*scale*(1-.7*k/gens)
    dev = world.make("rivals","dev-"+phase,"train",40 if phase=="pilot" else 200,rep=rep)
    losses = rollout(dev,theta,bio,mode,keep)
    return theta[losses.argmin()],losses.min()


def controls():
    checks = base.controls()
    theta = base.population("check",0,3)
    t = world.make("rivals","check","train",40)
    z = np.linspace(-1,1,40)[None,:]
    memory = np.zeros((3,40,4))
    for k,mode in enumerate(LABELS):
        value = route(z,theta,memory,mode,True)
        if k<3:
            assert np.all((value>0).sum(2)==(1,4,2)[k])
            assert np.allclose(value.sum(2),1)
        else:
            assert (abs(value)<=1).all()
        if k<2:
            ref = base.roll(t,theta,True,mode=="hard",True).mean(1)
            assert np.max(abs(rollout(t,theta,True,mode,True)-ref))<1e-10
        empty = theta.copy()
        empty[:,11:] = 0.
        zero = world.roll(t,True,lambda y,j,u:np.zeros((len(y),8)))["cost"].mean()
        assert np.max(abs(rollout(t,empty,True,mode,True)-zero))<1e-10
    return dict(**checks,agreement=True,two_active=True,matched_zero=True)


def measure(phase):
    ns,b,w = stats.dimensions(phase)
    layouts = 1 if phase=="pilot" else 12
    rows,interactions,models = [],[],[]
    start = monotonic()
    for family in ("D","E"):
        keep = family=="E"
        paired = {}
        for bio in (False,True):
            fitted = []
            for j in range(ns):
                fitted.append([fit(phase,j,bio,m,keep) for m in LABELS])
                if family=="D" and not bio and j==0 and (monotonic()-start)*ns*4>400:
                    raise RuntimeError("insufficient fit time")
            dev = np.array([[v[1] for v in group] for group in fitted])
            best = dev[:,1:].argmin(1)+1
            theta = np.array([[v[0] for v in group] for group in fitted])
            models.append(dict(family=family,world=world.NAMES[int(bio)],development=dev,best=best,
                           sha256=sha256(theta.tobytes()).hexdigest()))
            for graph in ("topology","roles"):
                outputs = []
                summary = []
                for k in range(layouts):
                    t = world.make("rivals",phase,graph,b*w,steps=16,rep=k)
                    tests = [rollout(t,theta[:,j],bio,m,keep,True) for j,m in enumerate(LABELS)]
                    outputs.append(np.stack([v[0] for v in tests]))
                    summary.append([v[1] for v in tests])
                # Layout, rule, horizon, seed, test world.
                test = np.stack(outputs)
                panel = test.mean(0)
                rivals = panel[best,1,np.arange(ns)]
                delta = rivals-panel[0,1]
                paired[bio,graph] = delta
                key = [family,bio,graph]
                profile = [{k:np.mean([s[j][k] for s in summary],axis=0) for k in summary[0][j]}
                           for j in range(4)]
                rows.append(dict(family=family,world=world.NAMES[int(bio)],graph=graph,profiles=profile,
                    prefix_costs=panel.mean((2,3)),by_layout=test[:,:,1].mean((2,3)),selected=rivals.mean(),
                    gain=stats.crossed(delta,"rivals",phase,key),
                    individual=[stats.crossed(panel[j,1]-panel[0,1],"rivals",phase,key+[j]) for j in (1,2,3)]))
        for graph in ("topology","roles"):
            interactions.append(dict(family=family,graph=graph,
                gain=stats.crossed(paired[True,graph]-paired[False,graph],"rivals",phase,[family,graph])))
    return dict(rows=rows,interactions=interactions,models=models,rules=LABELS,layouts=layouts,
                bits=base.kernel(b*w)[1],opportunities=dict(enriched=1.,unfiltered=np.mean(t.initial[:,0]<-1.25)))


def verify(z):
    assert len(z["rows"])==8 and abs(z["bits"]-1)<1e-4
    panel = {}
    for m in z["models"]:
        assert np.array_equal(np.array(m["development"])[:,1:].argmin(1)+1,m["best"])
    for r in z["rows"]:
        stats.check_crossed(r["gain"])
        means = np.mean(r["by_layout"],axis=0)
        assert abs(means-np.array(r["prefix_costs"])[:,1]).max()<1e-10
        assert abs(r["selected"]-means[0]-r["gain"]["mean"])<1e-10
        for j,x in enumerate(r["individual"],1):
            stats.check_crossed(x)
            assert abs(means[j]-means[0]-x["mean"])<1e-10
        assert all(abs(sum(x["dominant"])-1)<1e-10 for x in r["profiles"])
        panel[r["family"],r["graph"],r["world"]] = np.array(r["gain"]["components"])
    for r in z["interactions"]:
        stats.check_crossed(r["gain"])
        iso,bio = [panel[r["family"],r["graph"],w] for w in world.NAMES]
        assert abs(bio-iso-r["gain"]["components"]).max()<1e-10
    return dict(paired=True,development_only=True,rate=True)
