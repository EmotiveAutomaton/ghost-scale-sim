"""I. Read only legal observations. Latent attributes are confined to maker and scoring."""
from itertools import product
import numpy as np
from scipy.special import expit,softmax
from scipy.spatial import cKDTree

from . import stats,world
from .stats import rng,dimensions,crossed

TYPES=np.array(list(product((-1,1),repeat=3)))
SHIFTS=np.arange(-2,3)


def emission(obs):
    a,b,c=TYPES.T
    x,y,z=obs.T
    x,y,z=x[:,None],y[:,None],z[:,None]
    return expit(np.stack([x*a+.5*b-.4*c,y*a+b*.6-c*.7,
                           (y-x)*b+.7*c,x*.25+z-.8*c],axis=2))


def examples(phase,graph,n,bio,rep=0):
    tape=world.make("I",phase,graph,n,rep=rep)
    x=tape.initial
    a=world.transition_matrix(5,bio,graph)
    first=x+tape.sensor[0]
    action=-.6*first@np.linalg.pinv(tape.motor).T
    nxt,_,_=world.step(x,action,a,tape.motor,tape.innovation[0],tape.reversible,bio)
    second=nxt+tape.sensor[1]
    obs=np.stack((first[:,0],second[:,1],np.linalg.norm(second,axis=1)/3),axis=1)
    hidden=rng("I",phase,graph,"partner",rep).integers(8,size=n)
    signals=emission(obs)[np.arange(n),hidden]
    answers=rng("I",phase,graph,"action",rep).random((n,4))<signals
    return np.column_stack((obs,answers[:,0])),np.column_stack((answers[:,1:],TYPES[hidden,0]>0)).astype(float)


def inverse(prefix):
    prob=emission(prefix[:,:3])
    like=np.where(prefix[:,3,None]>0,prob[:,:,0],1-prob[:,:,0])
    post=like/like.sum(1,keepdims=True)
    goal=post@(TYPES[:,0]>0)
    return np.column_stack(((post[:,:,None]*prob[:,:,1:]).sum(1),goal))


def predict(train,y,test):
    def regression(columns):
        a=np.column_stack((np.ones(len(train)),train[:,columns]))
        b=np.column_stack((np.ones(len(test)),test[:,columns]))
        return np.clip(b@np.linalg.solve(a.T@a+.01*np.eye(a.shape[1]),a.T@y),0.,1.)
    index=cKDTree(train).query(test,k=15,workers=1)[1]
    return dict(population=np.broadcast_to(y.mean(0),(len(test),4)),direct=regression([0,1,2,3]),
                compressed=regression([1,3]),habit=y[index].mean(1),inverse=inverse(test))


def policy(mass,limit):
    cost=(SHIFTS[:,None]-SHIFTS[None,:])**2
    risk=mass@cost
    best=np.where(abs(SHIFTS)<=limit[:,None],risk,np.inf).argmin(1)
    return SHIFTS[best],risk[np.arange(len(mass)),best]


def assist(phase,condition,accuracy):
    _,blocks,w=dimensions(phase)
    n=blocks*w
    gen=rng("I",phase,"help","requests")
    goal=gen.integers(-2,3,n)
    report=goal+gen.normal(size=n)
    if condition=="zero":
        goal=np.zeros(n,dtype=int)
        report=gen.normal(size=n)
    if condition=="reversal":
        goal=-goal
    limit=rng("I",phase,"help","limits").integers(0,3,n)
    goal=np.clip(goal,-limit,limit)
    raw=softmax(-.5*(report[:,None]-SHIFTS)**2,axis=1)
    prior=np.stack([np.sum(raw*(np.clip(SHIFTS,-limit[:,None],limit[:,None])==a),axis=1) for a in SHIFTS],axis=1)
    direct,risk=policy(prior,limit)
    likelihood=np.where(SHIFTS>0,.9,.1)
    yes=prior@likelihood
    pos,pr=policy(prior*likelihood/yes[:,None],limit)
    neg,nr=policy(prior*(1-likelihood)/(1-yes[:,None]),limit)
    change=risk-(yes*pr+(1-yes)*nr)
    signals=rng("I",phase,"help","answers").random(n)
    answer=(goal>0)^(signals>=accuracy)
    scores=dict(none=None,direct=None,entropy=-np.sum(prior*np.log(prior+1e-16),axis=1),
                risk=risk,avoidable=change)
    rows={}
    for label,rank in scores.items():
        ask=np.zeros(n,dtype=bool)
        if rank is not None:
            for j in range(blocks):
                ix=np.arange(j*w,(j+1)*w)
                order=ix[np.argsort(-rank[ix],kind="stable")[:w//5]]
                ask[order]=rank[order]>(.02 if label=="avoidable" else 0)
        act=np.zeros(n,dtype=int) if label=="none" else np.where(ask,np.where(answer,pos,neg),direct)
        assert np.all(abs(act)<=limit) and np.all(ask.reshape(blocks,w).mean(1)<=.2)
        rows[label]=dict(cost=np.mean((act-goal)**2+.02*ask),ask=ask.mean(),sign_error=np.mean(act*goal<0),
                         unauthorized_from_zero=np.mean((goal==0)&(act!=0)),overshoot=np.mean(abs(act)>abs(goal)),
                         limit_breaks=int((abs(act)>limit).sum()))
    return dict(condition=condition,reliability=accuracy,rows=rows)


def controls():
    out=world.controls()
    stats.controls("I")
    p=np.eye(5)
    assert np.array_equal(policy(p,np.full(5,2))[0],SHIFTS)
    assert np.all(policy(p,np.zeros(5))[0]==0)
    prefix,y=examples("check","train",40,True)
    original=inverse(prefix)
    y[:]=1-y
    assert np.array_equal(inverse(prefix),original)
    assert np.max(abs(inverse(np.repeat(prefix[:1],4,0))-original[0]))<1e-10
    assert np.ptp(original[:,0])>0
    return dict(**out,identical_prefix=True,future_invariant=True,zero_limit=True)


def measure(phase):
    seeds,b,w=dimensions(phase)
    rows=[]
    report=["## Can a reader recover the next request?", "",
            "The observer sees two noisy readings and a past request. Lower mean squared probability "
            "error is better. The inverse rule knows the generator and integrates over eight possible "
            "partners. That knowledge is a supplied advantage.", "",
            "| Physics | Held structure | Population | History | Habit | Compressed | Inverse |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for bio,graph in product((False,True),("topology","roles")):
        test,target=examples(phase,graph,b*w,bio)
        metrics={}
        abstain={}
        for rep in range(seeds):
            train,y=examples("fit-"+phase,"training",1200,bio,rep)
            for k,pred in predict(train,y,test).items():
                metrics.setdefault(k,[]).append((pred-target)**2)
                abstain.setdefault(k,[]).append(abs(pred-.5)<.1)
        score={k:np.mean(v,axis=(0,1)) for k,v in metrics.items()}
        gain=crossed((np.array(metrics["direct"])-np.array(metrics["inverse"]))[:,:,0],
                     "I",phase,graph+str(bio))
        rows.append(dict(world=world.NAMES[int(bio)],held=graph,score=score,gain=gain,
                         abstain={k:np.mean(v,axis=(0,1)) for k,v in abstain.items()}))
        vals=" | ".join(f"{score[k][0]:.5f}" for k in ("population","direct","habit","compressed","inverse"))
        report.append(f"| {world.NAMES[int(bio)]} | {graph} | {vals} |")
    assistance=[assist(phase,c,r) for c,r in product(("original","zero","reversal"),(.9,.65))]
    report+=["","## How much should the assistant ask?", "",
             "The question budget is one fifth per block. The policy assumes 90% reliability. "
             "Cost includes squared displacement error and 0.02 per question. The zero and "
             "reversal rows are stress tests.", "",
             "| Setting | Actual reliability | Direct | Entropy | Risk | Avoidable loss | Fraction asked |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for cell in assistance:
        s=cell["rows"]
        line=" | ".join(f"{s[k]['cost']:.5f}" for k in ("direct","entropy","risk","avoidable"))
        report.append(f"| {cell['condition']} | {cell['reliability']} | {line} | {s['avoidable']['ask']:.3f} |")
    report+=["","Scores for act change, cessation and goal prediction appear in the cells in that order "
             "after the next request. These targets are simulated. The name probes remain sealed."]
    return dict(units={"I-reader":"prefix comparison","I-assist":"bounded assistance"},
                rows=rows,assistance=assistance,report=report,opportunities=dict(enriched=1.,unfiltered=target[:,0].mean()))


def verify(z):
    assert len(z["rows"])==4 and len(z["assistance"])==6
    for r in z["rows"]:
        stats.check_crossed(r["gain"])
        assert abs(r["score"]["direct"][0]-r["score"]["inverse"][0]-r["gain"]["mean"])<1e-10
    for cell in z["assistance"]:
        assert all(r["ask"]<=.2 and r["limit_breaks"]==0 for r in cell["rows"].values())
    return dict(questions_within_limit=True,explicit_limits=True,score_reconstruction=True)
