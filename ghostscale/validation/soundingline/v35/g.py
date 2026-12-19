"""G. Transparent one-step fixtures and a common noisy six-action simulation."""
from itertools import product
import numpy as np
from . import stats,world
from .stats import dimensions,rng,crossed


def partner(responsible,power,visible,reassured,future,responsive,welfare,distress,deficit,prior):
    benefit=power*deficit
    reputation=.16*visible*distress*(1-reassured)
    reciprocity=.25*future*responsive
    fixed=.1*future*(1-responsive)
    v=np.array([benefit*(welfare+reciprocity)+reputation+prior*.1*responsible-.08,
                reputation-.02*(1+reassured),.1*responsible*future*responsive-.07,
                .6*deficit*(welfare+reciprocity)-.09,0.])+fixed
    return ("help","display","retaliate","alternative","stop")[v.argmax()]


def rule(enforced,rewarded,agree,internal,release,resolved):
    loss=np.array([.4*enforced*(1-release)+.2*internal,.4*rewarded,.12*(1-agree)])
    checks=(.5*loss>.02)
    after=checks.copy()
    after[resolved]=False
    action=np.argmax([loss[0]+loss[1]*agree,loss[1]*(1-agree)])
    return dict(before=checks.astype(int),after=after.astype(int),stopped=int(checks[resolved]),
                prepared=int(enforced or internal),final=int(action==0 and loss.max()>0),
                private_cost=float(.02*after.sum()) if release else 0.)


def controls():
    stats.controls("G")
    assert partner(0,1,0,0,0,1,0,1,1,0)=="stop"
    assert partner(0,1,0,0,0,1,1,1,1,0)=="help"
    assert np.array_equal(rule(1,1,0,0,1,0)["before"],[0,1,1])
    assert np.array_equal(rule(1,1,0,0,0,1)["after"],[1,0,1])
    return dict(**world.controls(),one_shot=True,private_help=True,matched_twins=True)


def train(phase,rep):
    gen=rng("G","fit-"+phase,"praise","study",rep)
    gap=gen.uniform(0,2,(2400,5))
    noisy=gap+gen.normal(0,.5,gap.shape)
    weight=np.array([.6,1.4,.7,1.3,1.])
    difference=gap**2-np.maximum(0,gap-.5)**2
    reward=difference*weight
    reward[:,0]-=weight[1]*((gap[:,1]+.2)**2-gap[:,1]**2)
    signals=noisy**2-np.maximum(noisy-.5,0)**2
    beta=np.sum(signals*reward,axis=0)/np.sum(signals**2,axis=0)
    direct=np.linalg.lstsq(np.column_stack((noisy,np.ones(len(noisy)))),reward,rcond=None)[0]
    return beta,direct


def praise(phase,condition):
    ns,b,w=dimensions(phase)
    n=b*w
    gen=rng("G",phase,"praise","people")
    start=gen.uniform(.2,2,(n,5))
    noises=gen.normal(0,.5,(8,n,5))
    order=gen.permuted(np.tile(np.arange(5),(n,1)),axis=1)
    weights=np.array([.6,1.4,.7,1.3,1.])
    totals={}
    output={}
    for policy in ("gap","cycle","personal","donor","fitted","direct"):
        scores=[]
        for rep in range(ns):
            beta,coef=train(phase,rep)
            x=start.copy()
            cost=np.zeros(n)
            count=np.zeros(n)
            success=np.zeros(n)
            informed=np.zeros(n,dtype=bool)
            for j in range(8):
                obs=x+noises[j]*np.where(informed,.1,1.)[:,None]
                predicted=np.maximum(obs,0)
                if policy=="personal":
                    predicted=np.round(predicted,1)+order*.001
                if policy=="donor":
                    predicted=predicted*np.array([1,2,1,1,1])
                if policy=="fitted":
                    predicted=beta*(predicted**2-np.maximum(predicted-.5,0)**2)
                if policy=="direct":
                    predicted=np.column_stack((obs,np.ones(n)))@coef
                price=.18 if condition=="costly" else 0.
                signal={"useful":1.25,"irrelevant":0.,"costly":-price,"informative":.65*(j<7)}[condition]
                act=np.column_stack((predicted,np.full(n,signal))).argmax(1)
                if policy=="cycle":
                    act.fill(j%6)
                before=(x*x)@weights
                offered=act==5
                x=np.maximum(0,x-.5*(act[:,None]==np.arange(5)))
                x[:,1]+=.2*(act==0)
                if condition=="useful":
                    x[offered,4]=np.maximum(0,x[offered,4]-.9)
                informed=offered & (condition=="informative")
                after=(x*x)@weights
                success+=((success==0)&(after<before))*(j+1)
                cost+=after+price*offered
                count+=offered
            scores.append(np.stack((cost,after,count/8,np.where(success==0,9,success)),axis=1))
        totals[policy]=np.stack(scores)
        output[policy]=totals[policy].mean((0,1))
    return dict(signal=condition,metrics=output,difference=crossed(
        totals["direct"][:,:,0]-totals["fitted"][:,:,0],"G",phase,condition))


def measure(phase):
    partner_rows=[]
    for key in product((0,1),repeat=10):
        move=partner(*key)
        partner_rows.append(dict(inputs=key,choice=move))
    rules=[]
    for key in product((0,1),repeat=5):
        for who in range(3):
            rules.append(dict(inputs=key,resolves=who,**rule(*key,who)))
    trials=[praise(phase,c) for c in ("useful","irrelevant","costly","informative")]
    before=np.stack([r["before"] for r in rules])
    after=np.stack([r["after"] for r in rules])
    report=["## What makes checking stop?", "",
            f"In {len(rules)} constructed rule settings the mean number of checks moved from "
            f"{before.sum(1).mean():.3f} to {after.sum(1).mean():.3f} when one uncertainty resolved. "
            "The other checks were unchanged. Identical observed compliance alone cannot identify its motive.", "",
            "The partner fixture enumerates 1,024 combinations. A private, one-shot actor without "
            "an explicit concern or responsibility prior has no instrumental reason to help.", "",
            "## What if praise has consequences?", "",
            "Each cell gives cumulative weighted shortfall over eight voluntary steps. Lower is better. "
            "Every policy observes the same quality of noisy reading conditional on its previous choice.", "",
            "| Signal | Gap | Cycle | Personal | Donor | Fitted | Direct |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in trials:
        report.append("| "+row["signal"]+" | "+" | ".join(f"{v[0]:.4f}" for v in row["metrics"].values())+" |")
    report+=["","The cells also give residual, praise share and first useful step, coded nine if absent. "
             "The assumed worth of a signal enters action scoring explicitly. These fixtures do not infer motives."]
    return dict(units={"G-partner":"one-step fixture","G-rule":"selective cessation fixture","G-praise":"noisy comparison"},
        partner_order="responsible power visible reassured future responsive welfare distress deficit prior",
        partner=partner_rows,rules=rules,rule_order="enforced rewarded agree internal release",praise=trials,
        report=report,opportunities=dict(enriched=float(before.any(1).mean()),unfiltered=float((before!=after).mean())))


def verify(z):
    assert len(z["partner"])==1024 and len(z["rules"])==96
    for r in z["partner"]:
        if all(r["inputs"][i]==0 for i in (2,4,6,9)):
            assert r["choice"]=="stop"
    for r in z["rules"]:
        before=np.array(r["before"])
        before[r["resolves"]]=0
        assert np.array_equal(before,r["after"])
    for r in z["praise"]:
        stats.check_crossed(r["difference"])
        assert abs(r["metrics"]["direct"][0]-r["metrics"]["fitted"][0]-r["difference"]["mean"])<1e-10
    return dict(selective_checks=True,no_reward_private_null=True,paired_cost=True)
