"""D-return. Equal exposure to both actions on legal training data."""
import numpy as np

from . import stats
from .stats import rng,dimensions,crossed
from .exact import enumerate_source


def samples(phase,key,n,prob,rep):
    g=rng("D-return",phase,key,"context",rep)
    context=g.integers(2,size=n)
    q=np.array(prob)[context]
    first=rng("D-return",phase,key,"first",rep).random(n)<.8
    copy=rng("D-return",phase,key,"copy",rep).random(n)<q
    independent=rng("D-return",phase,key,"new",rep).random(n)<.8
    archive=rng("D-return",phase,key,"record",rep).random(n)<.78
    agreement=copy|(first==independent)
    # Terminal voting is identical across routing models.
    guess=.9*(.64+.16*q)>.75*(.68+.32*q)
    r=np.where(agreement&guess,.9*first,.75)-.02
    a=np.where(first==archive,.9*first,.75)-.03
    return context,np.column_stack((r,a)),agreement


def oracle(prob):
    v=np.array([[enumerate_source(q)[s] for s in ("repeat","archive")] for q in prob])
    return float(v.max(1).mean()-v.mean(0).max())


def controls():
    stats.controls("D-return")
    assert abs(oracle((0.,1.))-.0077)<1e-10 and abs(oracle((.5,.5)))<1e-10
    try:
        oracle((0.,2.))
    except ValueError:
        return dict(positive=True,empty=True,invalid_rejected=True)
    raise AssertionError("invalid copying")


def measure(phase):
    ns,b,w=dimensions(phase)
    out=[]
    for key,q in (("independent contrast",(0.,1.)),("removed",(.5,.5)),("restored",(0.,1.))):
        fits=[]
        development=[]
        for rep in range(ns):
            c,y,a=samples("fit-"+phase,key,8192,q,rep)
            table=np.stack([y[c==j].mean(0) for j in (0,1)])
            single=y.mean(0).argmax()
            separate=table.argmax(1)
            estimated=np.clip([(a[c==j].mean()-.68)/.32 for j in (0,1)],0,1)
            design=np.column_stack((np.ones(len(c)),estimated[c]))
            regression=np.linalg.lstsq(design,y,rcond=None)[0]
            continuous=(np.column_stack((np.ones(2),estimated))@regression).argmax(1)
            fits.append((single,separate,continuous))
            dc,dy,_=samples("development-"+phase,key,4096,q,rep)
            development.append((dy[np.arange(len(dc)),separate[dc]]-dy[:,single]).mean())
        for hold in ("position","coding"):
            c,y,_=samples(phase,key+"-"+hold,b*w,q,0)
            if hold=="coding":
                observed=1-c
                role=1-observed
                position=np.arange(2)
            else:
                role=c
                position=np.array([1,0])
            rewards=y[:,position]
            group=[]
            for single,split,reg in fits:
                payoff=lambda a:rewards[np.arange(len(c)),position[a]]
                group.append(np.stack([payoff(single),payoff(split[role]),payoff(reg[role])]))
            v=np.stack(group)
            out.append(dict(stage=key,hold=hold,oracle=oracle(q),forecast_price=np.mean(development),
                            means=v.mean((0,2)),sharing=crossed(v[:,1]-v[:,0],"D-return",phase,key+hold),
                            formula=crossed(v[:,1]-v[:,2],"D-return",phase,"single-"+key+hold)))
    return dict(units={"D-return":"source contrast removal and restoration"},rows=out,
                opportunities=dict(enriched=2/3,unfiltered=float(np.mean(c==0))))


def verify(z):
    assert len(z["rows"])==6
    for r in z["rows"]:
        for key,j in (("sharing",0),("formula",2)):
            stats.check_crossed(r[key])
            assert abs(r["means"][1]-r["means"][j]-r[key]["mean"])<1e-10
        assert abs(r["oracle"]-(0 if r["stage"]=="removed" else .0077))<1e-10
    return dict(arithmetic=True, paired=True, null=True)
