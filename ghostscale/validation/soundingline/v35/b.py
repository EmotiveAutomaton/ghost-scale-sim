"""B. An independently simulated pair of votes with legal cutoff histories."""
import numpy as np

from . import stats
from .exact import belief_tree, plan, source_checks
from .stats import crossed, dimensions, rng

DOSES = (0,1,4,16,64)
LAYOUTS = ("unchanged","position","name","internal_external")
RULES = ("archive","repeat","decline","bayes","role","location","cue","surface","disclosed")


def update(q, agree):
    return np.where(agree,q/(.68+.32*q),0.)


def tape(phase, key, n, width=1, rep=0):
    def u(kind):
        return rng("B",phase,key,kind,rep).random((n,width))
    first = u("first") < .8
    return first, first == (u("fresh") < .8), first == (u("archive") < .78)


def reward(t, q, belief, source):
    correct, independent, archive = t
    repeat = np.where(q,True,independent)
    # In a tied pair a fallback dominates a guess. Under copying even
    # an agreement may be too weak to support a directional choice.
    guess = .9*(.64+.16*belief) > .75*(.68+.32*belief)
    r = np.where(repeat & guess,.9*correct,.75)-.02
    a = np.where(archive,.9*correct,.75)-.03
    return np.where(source==0,r,np.where(source==1,a,.75))


def prior(phase, key, q, count, rep=0):
    n = len(q)
    t = tape(phase,key,n,64,rep)
    agree = np.logical_or(q[:,None],t[1])
    k = np.broadcast_to(count,(n,))
    always = np.all(agree | (np.arange(64)>=k[:,None]),axis=1)
    return np.where(always,1/(1+.68**k),0.)


def design(q, dose):
    return np.column_stack((np.ones_like(q),1-q,np.broadcast_to(np.log1p(dose)/np.log(65),q.shape),
                            np.maximum(0.,.066-.096*q)))


def fit(phase, rep):
    n=8192
    gen=rng("B","fit-"+phase,"training","regime",rep)
    q=gen.integers(2,size=n)
    k=gen.choice(DOSES,n)
    belief=prior("fit-"+phase,"practice",q,k,rep)
    x=design(belief,k)
    t=tuple(v[:,0] for v in tape("fit-"+phase,"return",n,1,rep))
    y=np.column_stack([reward(t,q,belief,j) for j in (0,1)])
    return np.linalg.lstsq(x,y,rcond=None)[0]


def controls():
    stats.controls("B")
    anchors=source_checks()
    assert np.allclose(update(.5,np.array([True,False])), [1/1.68,0],atol=1e-12,rtol=0)
    # A perfect copy cannot disagree, and trying it never beats declining.
    t=tape("fixture","empty",40)
    assert np.all(reward(t,1,1,0)==.73)
    assert np.all(reward(t,0,0,2)==.75)
    assert reward((True,True,False),0,0,0) > reward((True,True,False),0,0,1)
    assert np.argmax([.796,.7806]) != np.argmax([.73,.7806])
    return dict(anchors=anchors, reset_placebo=True, copied_penalty=.02, paired=True)


def switch(phase, q0, models, p0, name, reliability):
    n = len(q0)
    ts=tape(phase,"reversal",n,40)
    rows={}
    for rule in ("bayes","change_point","role","location"):
        series=[]
        for model in models:
            p=p0.copy()
            errors=[]
            rewards=[]
            for j in range(40):
                if j==32 and reliability:
                    p=p*(1-reliability)+(1-p)*reliability
                elif rule=="change_point":
                    p=p*(31/32)+(1-p)/32
                q=q0 if j<32 else 1-q0
                if rule in ("bayes","change_point"):
                    pick=(np.maximum(.73,.796-.096*p) <= .7806).astype(int)
                else:
                    pick=(design(p,16) @ model).argmax(1)
                t=tuple(v[:,j] for v in ts)
                rewards.append(reward(t,q,p,pick))
                errors.append(pick!=q)
                agree=np.logical_or(q,t[1])
                p=np.where(pick==0,update(p,agree),p)
            series.append((np.stack(errors,1),np.stack(rewards,1)))
        err, pay = (np.stack([pair[i] for pair in series]) for i in range(2))
        late=err[:,:,32:]
        first=np.where((~late).any(2), (~late).argmax(2)+1,9)
        rows[rule]=dict(first_eight=late.mean((0,1)),pre_error=err[:,:,:32].mean(),
                        free_payoff=pay.mean(), after_payoff=pay[:,:,32:].mean(),
                        recovery_by_eight=(first<=8).mean(), censored_nine_mean=first.mean(),
                        by_old_regime=[late[:,q0==v].mean((0,1)) for v in (0,1)])
        if rule=="change_point":
            change=late.astype(float)
        if rule=="role":
            rows["excess"]=crossed((late-change).mean(2),"B",phase,"switch-"+name)
    return rows


def measure(phase):
    ns, nb, batch=dimensions(phase)
    n=nb*batch
    models=[fit(phase,i) for i in range(ns)]
    q0=rng("B",phase,"evaluation","regime").integers(2,size=n)
    t=tuple(v[:,0] for v in tape(phase,"free",n))
    redrawn=rng("B",phase,"reset","today").integers(2,size=n)
    table=[]
    curves=[]
    for dose in DOSES:
        p=prior(phase,"practice",q0,dose)
        pred=np.stack([(design(p,dose)@model).argmax(1) for model in models])
        bayes=(np.maximum(.73,.796-.096*p)<=.7806).astype(int)
        scores=[]
        for layout in LAYOUTS:
            choices=[1,0,2,bayes,pred,pred^(layout=="position"),pred^(layout=="name"),
                     pred^(layout=="internal_external"),q0]
            by={}
            for rule, raw in zip(RULES,choices):
                choice=np.broadcast_to(raw,pred.shape)
                belief=q0 if rule=="disclosed" else p
                sample=reward(t,q0,belief,choice)
                by[rule]=dict(payoff=sample.mean(),archive=(choice==1).mean(),repeat=(choice==0).mean(),
                              decline=(choice==2).mean(),net_after_training=sample.mean()-.02*dose)
                if rule=="role":
                    role=sample
                if rule=="location":
                    location=sample
            table.append(dict(dose=dose,layout=layout,forced_cost=.02*dose,free_steps=1,policies=by))
            if layout=="position":
                scores=crossed(role-location,"B",phase,"position-"+str(dose))
        reset=reward(t,redrawn,.5,pred)
        base=reward(t,redrawn,.5,1)
        curves.append(dict(dose=dose,role_minus_habit=scores,
                           reset_obsolete_minus_archive=crossed(reset-base,"B",phase,"reset-"+str(dose)),
                           optimal_reset_expected=.7806, obsolete_expected=.7806-.0506*(pred==0).mean()))
    init=prior(phase,"pre-switch",q0,16)
    swaps={k:switch(phase,q0,models,init,k,v) for k,v in
           (("silent",0.),("reliable",1.),("unreliable",.75))}
    horizons=[dict(trials=j, first=plan(j)[1],mean=plan(j)[0]/j,
                   paid_mean=belief_tree(j,paid=True)[0]/j) for j in (8,32)]
    scope="excluded pilot" if phase=="pilot" else "first learned comparison"
    return dict(units={"B-history":scope,"B-swap":scope,"B-reset":scope},training_examples=8192,
                layout=table,curve=curves,switch=swaps,horizon=horizons,forced_steps=list(DOSES),
                free_clock=[32,8],n=n,independent_fraction=(q0==0).mean(),
                opportunities=dict(remapped=1.,flip=1.,natural=(q0==0).mean()),
                storage_coefficients=int(models[0].size),score_multiply_adds=8,role_lookup=1)


def verify(z):
    assert len(z["layout"])==20 and len(z["curve"])==5
    for row in z["layout"]:
        assert row["free_steps"]==1 and row["forced_cost"]==.02*row["dose"]
        p=row["policies"]
        assert abs(p["decline"]["payoff"]-.75)<1e-10
        assert abs(p["role"]["payoff"]-p["role"]["net_after_training"]-row["forced_cost"])<1e-10
        if row["layout"]=="position":
            assert abs(p["role"]["archive"]+p["location"]["archive"]-1)<1e-10
            curve=next(c for c in z["curve"] if c["dose"]==row["dose"])
            assert abs(p["role"]["payoff"]-p["location"]["payoff"]-curve["role_minus_habit"]["mean"])<1e-10
        else:
            assert p["role"]==p["location"]
    for c in z["curve"]:
        stats.check_crossed(c["role_minus_habit"])
        stats.check_crossed(c["reset_obsolete_minus_archive"])
        assert c["obsolete_expected"]<=c["optimal_reset_expected"]
    for v in z["switch"].values():
        stats.check_crossed(v["excess"])
        assert len(v["role"]["first_eight"])==8
        assert abs(np.mean(v["role"]["first_eight"])-np.mean(v["change_point"]["first_eight"])
                   -v["excess"]["mean"])<1e-10
    assert z["free_clock"]==[32,8]
    return dict(matched_layout=True,free_clock=True,independent_differences=True,reset_ceiling=True)
