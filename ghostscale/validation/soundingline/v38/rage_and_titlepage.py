"""This is a demonstration in a made world, not evidence about people."""
from fractions import Fraction
from functools import lru_cache
from itertools import product
import numpy as np
from .design import require,WIDTHS
from .stats import means,summary

ARMS=("sycophantic-affirm","hollow-sorry-warmth","moralized-reframe",
      "single-plan-guess","bare-question-first","titlepage-2vector","unstructured-wall-2plan")
DAYS=60


def posterior(q,ratio):
    return q*ratio/(1-q+q*ratio)


def warmth(q):
    # Context determines how diagnostic an apology is of intentional action.
    lr=np.interp(q,[0.,.2,.45,.55,1.],[.5,.5,1.,207/22,207/22])
    return float(posterior(q,lr))


def exact():
    p=Fraction(11,20)
    updated=posterior(p,Fraction(207,22))
    history=[p,updated,posterior(updated,Fraction(1,20))]
    require(updated==Fraction(23,25) and p<Fraction(17,20)<updated and
            history[-1]<p and np.isclose(warmth(.55),float(updated)),"R0 posterior")
    # H(.10) < .60, so a prior-only MAP guess loses more than .10 whenever H > .60.
    h=-(.1*np.log2(.1)+.9*np.log2(.9))
    costs=[Fraction(1,10),Fraction(3,20),Fraction(1,25)]
    require(h<.60 and max(1-costs[0],1-costs[1])<1-costs[2],"R0 disclosure")
    return dict(posterior=[str(x) for x in history],reconciliation=[str(1-x) for x in history],
                entropy_at_tenth=h,upper_bounds=["9/10","17/20"],title="24/25",
                branches=[[1,0],[0,1]])


def legacy():
    # Checked only after the predecessor releases the shared queue.
    from ..v37 import f
    count=0
    for c in f.cells():
        value,_,_=f.optimal(c)
        f.control(c,value)
        count+=1
    require(count==7776,"legacy parity")
    return count


def policies(c):
    if c["world"]=="menu":
        return tuple("menu-"+str(k) for k in WIDTHS)
    if c["world"]=="crossover":
        return ("neutral","hollow-sorry-warmth","rule-change")+(("stop-then-title",) if c["renew"] else ())
    return ARMS+(("warm-single",) if c["world"]=="slip" else ())+(("stop-then-title",) if c["renew"] else ())


def offer(c,name):
    q,alpha=c["q"],c["alpha"]
    if name=="neutral":
        return q,.65,.18,.0,.02
    if name=="sycophantic-affirm":
        return posterior(q,3.),1.0,.08,0.,.12
    if name=="hollow-sorry-warmth":
        p=warmth(q)
        return p,.78,.45 if q<.45 else .12,0.,.13 if q>=.5 else .01
    if name=="moralized-reframe":
        return q,.70-c["moral"],.58*(1-c["moral"]),c["moral"],.1+c["moral"]/2
    if name=="rule-change":
        return posterior(q,.1),.72,.94,.09,.02
    if name=="warm-single":
        return q,.84,.9,0.,.01
    if name in ("single-plan-guess","menu-1"):
        return q,.84,.90,0.,.01
    if name=="bare-question-first":
        return q,.84-c["fee"],.92,c["fee"]*.35,.04
    if name=="unstructured-wall-2plan":
        return q,.84-.22,.82,.22,.07
    if name=="stop-then-title":
        return posterior(q,.15),.76,.95,.08,.01
    require(name=="titlepage-2vector" or name.startswith("menu-"),"policy")
    width=2 if name=="titlepage-2vector" else int(name[-1])
    friction=.04+.018*(width-2)**2
    return q,.84-friction,.90,friction,.01


def components(c,name):
    """Enumerate the initiating loss, private priority, reader correctness, response and exit."""
    p,vote,resolve,price,push=offer(c,name)
    q,pi,alpha=c["q"],c["pi"],c["alpha"]
    single=name in ("single-plan-guess","menu-1","warm-single")
    for rule,lock,right in product((0,1),repeat=3):
        prob=(q if rule else 1-q)*(pi if lock else 1-pi)*(alpha if right else 1-alpha)
        if not prob:
            continue
        wrong=single and not right
        # An undo fixes this loss. A lock against an actual rule also prevents recurrence.
        response=resolve*(.13 if wrong else 1.)
        if name=="rule-change" and not (lock or rule):
            response*=.65
        rage=p*(1.25 if lock else .85)
        exit_rate=min(.95,push+.08*rage+.19*wrong)
        for accepted,left in product((0,1),repeat=2):
            mass=prob*(response if accepted else 1-response)*(exit_rate if left else 1-exit_rate)
            if not mass:
                continue
            fixed=accepted and not left
            calm=float(fixed)*(1+.20*(rule==lock))-.50*wrong-.35*left-price
            calm-=.18*rage*(not fixed)
            recurring=(.008+.035*rule)*(1+.5*lock)
            rate=recurring*(.20 if fixed and rule and not lock else float(not fixed))
            interim=.018*rage+.30*recurring
            if name=="stop-then-title":
                interim=.003*rage
            if c["world"]=="vent":
                calm=rate=interim=0.
                left=0
            yield mass,np.array([vote,calm,interim,rate,float(left),float(wrong),rage,p])


@lru_cache(None)
def timing(half,renew):
    # A shock resets the stress clock. Half-life implies stress 2**(-age/half).
    need=int(np.floor(np.log2(10)*half))+1
    shock=.10 if renew else 0.
    live=np.zeros(need)
    live[0]=1
    times=[]
    for step in range(1,DAYS+1):
        out=(1-shock)*live[-1]
        if step==DAYS:
            out=live.sum()
        times.append(out)
        live=np.r_[shock*live.sum(),(1-shock)*live[:-1]]
    require(np.isclose(sum(times),1),"unsettled loss")
    return np.array(times)


def bellman(half,renew):
    """Backward accumulated waiting cost, independent of the forward settling distribution."""
    k=int(np.floor(np.log2(10)*half))+1
    shock=.10 if renew else 0.
    value=np.zeros(k)
    for _ in range(DAYS):
        value=1+shock*value[0]+(1-shock)*np.r_[value[1:],0.]
    return value[0]


def payoff(v,t):
    ballot,calm,interim,rate,exit_,wrong,rage,p=v.T
    life=calm-interim*t-rate*(DAYS-t)-.01*exit_*(DAYS-t)
    return np.column_stack((ballot,calm,life,exit_,wrong,rage,p))


@lru_cache(maxsize=16)
def distribution(items,name):
    c=dict(items)
    delay=timing(c["half"],c["renew"])
    dates=np.flatnonzero(delay>0)
    active=list(components(c,name))
    probs=np.array([x for x,y in active])
    states=np.stack([y for x,y in active])
    expected=probs@payoff(states,bellman(c["half"],c["renew"]))
    mass=(probs[:,None]*delay[dates]).ravel()
    score=payoff(np.repeat(states,len(dates),axis=0),np.tile(dates+1,len(states)))
    require(np.isclose(mass.sum(),1) and np.allclose(mass@score,expected,rtol=0,atol=1e-11),
            "Bellman versus forward pricing")
    return expected,mass,score


def parity(c,rng,repaired=False):
    # Two thousand randomized strata for the numerical check only. Primary lives are IID.
    tests=[]
    for name in policies(c):
        value,mass,score=distribution(tuple(sorted(c.items())),name)
        order=np.argsort(score[:,2] if not repaired else score[:,1],kind="stable")
        samples=(np.arange(2000)+rng.random(2000))/2000
        draw=score[order[np.searchsorted(np.cumsum(mass[order]),samples)]]
        sem=draw[:,:3].std(0,ddof=1)/np.sqrt(2000)
        delta=abs(draw[:,:3].mean(0)-value[:3])
        tests.append(dict(name=name,error=delta,se=sem,passed=bool((delta<=2*sem+1e-10).all())))
    return tests


def corners(repaired=False):
    checks=[]
    for i,(q,pi,a,m,fee) in enumerate(product((.2,.8),(.1,.9),(.5,1.),(.2,.5),(.1,.4))):
        cell=dict(world="conflict",q=q,pi=pi,alpha=a,moral=m,fee=fee,half=4,renew=False)
        from .design import address
        rng=np.random.default_rng([38,address("R1","parity",dict(cell,attempt=int(repaired)),"world",i),1])
        checks.append(dict(cell=cell,checks=parity(cell,rng,repaired)))
    return checks


def panel(c,rng,resample,repair=False,n=200):
    names=policies(c)
    # Shared inverse-CDF uniforms preserve pairing across policies. Distinct lives are independent.
    uniforms=rng.random(n)
    prices=[]
    raw=[]
    for name in names:
        value,prob,score=distribution(tuple(sorted(c.items())),name)
        prices.append(value)
        raw.append(score[np.searchsorted(np.cumsum(prob),uniforms)])
    rows=np.stack(raw,axis=1)
    exact_values=np.stack(prices)
    target=names.index("titlepage-2vector") if "titlepage-2vector" in names else 1
    delta=rows[:,target:target+1,:3]-rows[:,:,:3]
    estimate=summary(delta.mean(0),means(delta,resample))
    margin=.02*np.abs(rows[:,:,:3].mean(0))
    calls=(estimate["estimate"]>=margin)&(estimate["low"]>0)
    return dict(arms=names,exact=exact_values,target=target,estimate=estimate,calls=calls,
                raw=rows,mean=rows.mean(0),n=n)
