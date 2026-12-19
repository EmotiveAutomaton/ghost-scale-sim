"""C. Gaussian value of a look, fitted lines and a charged transfer comparison."""
from itertools import combinations

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr

from . import stats
from .stats import rng, dimensions, crossed


def gain(m, scale):
    a=np.abs(m)
    t=a/np.maximum(scale,1e-18)
    return np.where(scale>0,scale*np.exp(-.5*t*t)/np.sqrt(2*np.pi)-a*ndtr(-t),0.)


def unit(x):
    length=np.linalg.norm(x,axis=-1,keepdims=True)
    if np.any(length<1e-14):
        raise ValueError("zero orientation")
    return x/length


def controls():
    stats.controls("C")
    ref=0.
    for m in (-1.,0.,.3):
        for s in (0.,.4,1.2):
            y=quad(lambda x:max(0.,s*x-abs(m))*np.exp(-x*x/2)/np.sqrt(2*np.pi),
                   abs(m)/s if s else 0., np.inf,epsabs=1e-13)[0]
            ref=max(ref,abs(float(gain(m,s))-y))
    assert ref<1e-10
    r=rng("C","check",0,"rotation")
    x,a,b,u=r.normal(size=(4,5))
    u=unit(u)
    q=np.linalg.qr(r.normal(size=(5,5)))[0]
    cov=np.diag(np.arange(1.,6.))
    effect=lambda d,c,v:abs(d@c@v)/np.sqrt(v@c@v+.25)
    assert abs(effect(a-b,cov,u)-effect((a-b)@q,q.T@cov@q,u@q))<1e-10
    assert abs((a-b)@(x-(a+b)/2) - ((x-b)@(x-b)-(x-a)@(x-a))/2)<1e-10
    assert gain(0,0)==0 and gain(0,1)>.07
    try:
        unit(np.zeros((1,5)))
    except ValueError:
        return dict(quadrature_error=ref,rotation=True,placebo=True,zero_rejected=True)
    raise AssertionError("zero accepted")


def directions(gen,n,case):
    pairs=np.array(list(combinations(range(5),2)))
    i,j=pairs[gen.integers(len(pairs),size=n)].T
    base=unit(np.eye(5)[i]-np.eye(5)[j])
    if case=="pure":
        return base
    perturb=gen.normal(size=(n,5))
    return unit(base+.18*perturb) if case=="blurred" else unit(perturb)


def fit(train,k):
    chosen=[train[0]]
    best=np.zeros(len(train))
    for _ in range(1,k):
        best=np.maximum(best,abs(train@chosen[-1]))
        if best.min()>=1-1e-12:
            break
        chosen.append(train[best.argmin()])
    lines=np.stack(chosen)
    for _ in range(4):
        label=abs(train@lines.T).argmax(1)
        for j in range(len(lines)):
            subset=train[label==j]
            if len(subset):
                lines[j]=np.linalg.eigh(subset.T@subset)[1][:,-1]
    return lines


def anchor(phase,rep,case):
    n,k=(300,500) if phase=="pilot" else (3500,12000)
    train=directions(rng("C","fit-"+phase,case,"orientation",rep),n,case)
    test=directions(rng("C",phase,case,"orientation",rep),k,case)
    margin=rng("C",phase,"same","margin",rep).normal(size=k)
    ceiling=gain(margin,1/np.sqrt(1.25)).mean()
    row=[]
    for size in (1,2,4,6,8,10,12,16,24,32,48,64,128,256):
        if size>64 and (phase=="pilot" or row[-1]["gross_fraction"]-row[-2]["gross_fraction"]<.01):
            break
        lines=fit(train,size)
        s=abs(test@lines.T).max(1)/np.sqrt(1.25)
        row.append(dict(capacity=size,used=len(lines),gross_fraction=gain(margin,s).mean()/ceiling,
                        squared_error=np.mean(1-1.25*s**2)))
    return dict(seed=rep,case=case,train=n,test=k,curve=row,
                censored=row[-1]["gross_fraction"]-row[-2]["gross_fraction"]>=.01)


def features(d,m):
    return np.stack((np.ones_like(d),abs(d),d*d,np.broadcast_to(abs(m),d.shape),abs(m)*abs(d),
                     np.broadcast_to(m*m,d.shape)),axis=-1)


def paid(phase,hold):
    n,b,w=dimensions(phase)
    count=b*w
    gen=rng("C",phase,hold,"held")
    truth=unit(gen.normal(size=(8,5)))
    a=gen.integers(6,8,count)
    other=gen.integers(0,6,count)
    d=unit(truth[a]-truth[other])
    margin=gen.normal(size=(count,1))
    signal=unit(gen.normal(size=(count,8,5)))
    if hold=="mixed":
        d=unit(.7*d+.3*unit(gen.normal(size=(count,5))))
        signal=signal[:,::-1]
    actual=np.abs((signal*d[:,None,:]).sum(2))
    gross=gain(margin,actual/np.sqrt(1.25))-.07
    values=[]
    panels=[]
    for seed in range(n):
        tr=rng("C","fit-"+phase,hold,"interventions",seed)
        learned=truth+tr.normal(0,.5,(64,8,5)).mean(0)
        pairs=np.array(list(combinations(range(6),2)))[tr.integers(15,size=3500)]
        diff=unit(learned[pairs[:,0]]-learned[pairs[:,1]])
        true_diff=unit(truth[pairs[:,0]]-truth[pairs[:,1]])
        m=tr.normal(size=3500)
        obs=unit(tr.normal(size=(3500,5)))
        labels=gain(m,abs((obs*true_diff).sum(1))/np.sqrt(1.25))-.07
        x=features((obs*diff).sum(1),m)
        coefs=np.linalg.lstsq(x,labels,rcond=None)[0]
        est=unit(learned[a]-learned[other])
        dots=np.sum(signal*est[:,None,:],axis=2)
        geom=gain(margin,abs(dots)/np.sqrt(1.25))-.07
        direct=features(dots,margin)@coefs
        def score(pred,ops):
            pick=pred.argmax(1)
            look=pred.max(1)>0
            return np.where(look,gross[np.arange(count),pick],0.)-ops*.00001
        first=score(geom,40)
        second=score(direct,88)
        values.append(np.stack((first,second),1))
        benefit=geom.max(1)
        delta=first-second
        top=max(1,count//4)
        selected=np.argsort(benefit)[-top:]
        bins=np.minimum(9,(abs(margin[:,0])*5).astype(int))
        matched=np.array([tr.choice(np.where(bins==bins[i])[0]) for i in selected])
        panels.append([delta[idx].mean() for idx in (selected,np.argsort(abs(margin[:,0]))[:top],
                       np.argsort(np.max(abs(geom-direct),1))[-top:],matched)])
    y=np.stack(values)
    candidate=y[:,:,0]
    rival=y[:,:,1]
    return dict(held=hold,geometric=candidate.mean(),direct=rival.mean(),
                reference=np.maximum(gross.max(1),0).mean(),opportunity=(gross.max(1)>0).mean(),
                difference=crossed(candidate-rival,"C",phase,hold),
                corners=dict(zip(("advantage","tie","disagreement","intensity_control"),np.mean(panels,axis=0))))


def measure(phase):
    rows=[anchor(phase,i,case) for case in ("pure","blurred","uniform") for i in range(dimensions(phase)[0])]
    held=[paid(phase,k) for k in ("new_columns","mixed")]
    common=[dict(loss=l,alignment=u,net=gain(0.,u/np.sqrt(1.25))-.07) for l in (0,4,16) for u in (0.,1.)]
    return dict(units={"C-anchor":"free reference","C-paid":"paid transfer","C-corners":"descriptive"},
                anchor=rows,paid=held,common=common,price=.07,multiply_add_price=.00001,
                operations=[40,88],control="zero act",opportunities=dict(enriched=.5,unfiltered=held[0]["opportunity"]))


def verify(z):
    for r in z["anchor"]:
        if r["case"]=="pure":
            at10=next(p for p in r["curve"] if p["capacity"]==10)
            assert abs(at10["gross_fraction"]-1)<1e-10
        assert all(0<=x["gross_fraction"]<=1+1e-10 for x in r["curve"])
    for row in z["paid"]:
        stats.check_crossed(row["difference"])
        assert abs(row["geometric"]-row["direct"]-row["difference"]["mean"])<1e-10
    for j in (0,1):
        assert np.ptp([r["net"] for r in z["common"] if r["alignment"]==j])==0
    return dict(pure_ten=True, common_cancellation=True, paired_reconstruction=True)
