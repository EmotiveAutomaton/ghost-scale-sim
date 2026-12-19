"""E. Matched-rate temporal histories plus distinct stopping and intervention fixtures."""
import numpy as np
from . import stats, rates

INTERVENTIONS=("unchanged","resolved","irrelevant","moved","interrupt")


def posterior(p,vote):
    like=np.where(vote,.75,.25)
    return p*like/(p*like+(1-p)*(1-like))


def choose(p):
    return np.where(p>.85,1,np.where(p<.15,0,2))


def controls():
    stats.controls("E")
    out=rates.controls()
    p=posterior(.5,True)
    assert choose(p)==2 and choose(posterior(p,True))==1 and choose(posterior(p,False))==2
    assert abs(posterior(p,False)-.5)<1e-10
    assert np.array_equal(choose(np.array([.1,.5,.9])),[0,2,1])
    out.update(joint_only=True,markov_identity=True)
    return out


def panel(phase):
    seeds,b,w=stats.dimensions(phase)
    n=b*w
    gen=stats.rng("E",phase,0,"targets")
    initial=gen.integers(2,size=n)
    flips=gen.random((n,8))>.95
    target=(initial[:,None]+flips.cumsum(axis=1))%2
    alt=gen.permuted(target,axis=1)
    assert np.array_equal(target.sum(1),alt.sum(1))
    noises=stats.rng("E",phase,0,"signals").random((n,8,2))>.75
    random=stats.rng("E",phase,0,"swap").integers(2,size=n)
    summaries={}
    for name,truth in (("clustered",target),("shuffled",alt)):
        results={}
        for rule in ("option","recurrent","leaky","change_point","habit"):
            gains=[]
            stops=[]
            for rep in range(seeds):
                # Train the symmetric transition estimate on separate lifetime samples.
                train=stats.rng("E","fit-"+phase,0,"transitions",rep).random(800)<.95
                persistence=(train.sum()+1)/(len(train)+2)
                belief=np.full(n,.5)
                memory=np.full(n,-1)
                rewards=[]
                empty=[]
                for j in range(8):
                    old=belief
                    first=truth[:,j]^noises[:,j,0]
                    second=truth[:,j]^noises[:,j,1]
                    if rule=="option":
                        prior=np.where(memory<0,.5,np.where(memory==1,persistence,1-persistence))
                    elif rule=="recurrent":
                        prior=belief*persistence+(1-belief)*(1-persistence)
                    elif rule=="change_point":
                        prior=.95*belief+.05*(1-belief)
                    elif rule=="leaky":
                        prior=.25+.5*belief
                    else:
                        prior=np.full(n,.5)
                    p=posterior(prior,first)
                    inspect=choose(p)==2
                    belief=np.where(inspect,posterior(p,second),p)
                    action=choose(belief)
                    if rule=="option":
                        memory=np.where(action==2,-1,action)
                    rewards.append(np.where(action==2,.85,action==truth[:,j])-.002*(1+inspect.astype(int)))
                    empty.append(~inspect)
                gains.append(np.stack(rewards,1).mean(1))
                stops.append(np.stack(empty,1).mean(1))
            results[rule]=dict(payoff=np.mean(gains),first_stop=np.mean(stops))
            if rule=="option":
                option=np.stack(gains)
            if rule=="recurrent":
                results["paired"]=stats.crossed(option-np.stack(gains),"E",phase,name)
        summaries[name]=results
    # Same truth, first observation, time, sufficient belief and available menu.
    first=target[:,4]^noises[:,4,0]
    second=target[:,4]^noises[:,4,1]
    belief=posterior(.5,first)
    cached=target[:,3]^noises[:,3,0]
    clones=[]
    for event in INTERVENTIONS:
        resolved=event=="resolved"
        moved=event=="moved"
        interrupted=event=="interrupt"
        for release in (False,True):
            reads={}
            for label,slot in (("original",cached),("opposite",1-cached),("random",random),("restored",cached.copy())):
                # The memory biases a choice only under ambiguous current evidence.
                go=(slot!=first) & release & (not resolved)
                q=np.where(go,posterior(belief,second),belief)
                command=np.where(resolved,2,choose(q))
                markov=choose(np.where(release,posterior(belief,second),belief))
                reads[label]=dict(first=float(first.mean()),second=go.mean(),location=np.mean(first^moved),
                    prepare=(slot==first).mean(),switch=(go & (first!=second)).mean(),repair=(command!=2).mean(),
                    stop=(~go).mean(),resume=(go & interrupted).mean(),
                    payoff=np.where(command==2,.85,command==target[:,4]).mean()-.002*go.mean(),
                    markov=(markov==1).mean())
            clones.append(dict(event=event,evidence=release,readouts=reads))
    return summaries,clones


def measure(phase):
    results,contrasts=rates.compare("E",phase,history=True)
    temporal,clones=panel(phase)
    summary=rates.report(results,contrasts)
    summary+=["","## Independent stopping and replacement fixtures","",
              "The separate binary task allows at most two paid observations. Neither single vote "
              "displaces the fallback. Two matching votes do. This is a supplied memory rule. "
              "The paired difference is option payoff less recurrent payoff.", "",
              "| Episodes | Option | Recurrent | Leaky | Change point | Habit | Difference |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name,r in temporal.items():
        scores=" | ".join(f"{r[k]['payoff']:.5f}" for k in ("option","recurrent","leaky","change_point","habit"))
        summary.append(f"| {name} | {scores} | {r['paired']['mean']:.5f} |")
    summary+=["","The cloned intervention restores the saved field exactly. A supplied stopping rule "
              "and a leaky physical prefix are separate probes. A claim that learned internal options "
              "caused the response remains open. No name entered training."]
    return dict(units={"E-end":"constructed stopping comparison","E-clone":"matched clones",
                       "E-rescue":"state replacement fixture only"},results=results,contrasts=contrasts,
                temporal=temporal,clones=clones,report=summary,
                opportunities=dict(enriched=.5,unfiltered=results[0]["opportunity"]))


def verify(z):
    out=rates.verify(z)
    assert len(z["clones"])==10
    for c in z["clones"]:
        r=c["readouts"]
        assert r["original"]==r["restored"]
        assert len({s["markov"] for s in r.values()})==1
        if c["event"]=="resolved" or not c["evidence"]:
            assert all(s["stop"]==1 for s in r.values())
        if c["event"]=="unchanged" and c["evidence"]:
            assert abs(r["original"]["second"]+r["opposite"]["second"]-1)<1e-10
    for s in z["temporal"].values():
        stats.check_crossed(s["paired"])
        assert abs(s["option"]["payoff"]-s["recurrent"]["payoff"]-s["paired"]["mean"])<1e-10
    return dict(**out,matched_clones=True,restoration=True,causal_reading="held")
