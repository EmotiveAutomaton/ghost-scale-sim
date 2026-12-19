"""H. Population selection, independent random search and local adaptation."""
import numpy as np
from . import world, stats
from .stats import rng, crossed, dimensions


def evaluate(genomes,t,bio,reverse=False):
    num=len(genomes)
    n,d=t.initial.shape
    x=np.broadcast_to(t.initial,(num,n,d)).copy()
    a=world.transition_matrix(d,bio,t.graph)
    memory,attention,learning=[g[:,None,None] for g in genomes.T]
    state=np.zeros_like(x)
    pred=np.zeros_like(x)
    inverse=np.linalg.pinv(t.motor)
    effort=[]
    fitness=[]
    for j,(eps,observe) in enumerate(zip(t.innovation,t.sensor)):
        readout=x+observe
        if j==0:
            state=readout
        else:
            state=memory*pred+(1-memory)*readout
        weight=.2+.8*attention
        drive=-weight*np.sign(state)*np.maximum(abs(state)-.25,0)
        # An announced change becomes available one step after reversal.
        mapping=-1 if reverse and j>len(t.sensor)//2 else 1
        actual=-1 if reverse and j>=len(t.sensor)//2 else 1
        cmd=drive@inverse.T*mapping
        nxt,cost,barrier=world.step(x,cmd,a,t.motor*actual,eps,t.reversible,bio)
        pred=state@a.T+drive+learning*(readout-state)
        in_band=np.mean(abs(nxt)<=.25,axis=-1)
        fitness.append(in_band-.02-.05*np.sum(cmd*cmd,axis=-1)-barrier)
        effort.append(cost)
        x=nxt
    return np.stack(fitness,axis=2),np.stack(effort,axis=2)


def fit(phase,rep,bio,count=16,generations=8,lives=8):
    random=rng("H","fit-"+phase,"selection","genes",rep)
    init=random.random((count,3))
    pop=np.stack([init]*3)
    curve=[]
    for j in range(generations):
        tape=world.make("H","fit-"+phase,j,lives,rep=rep)
        scores,_=evaluate(pop.reshape(-1,3),tape,bio)
        scores=scores.mean((1,2)).reshape(3,count)
        curve.append(scores.mean(1).tolist())
        order=np.argsort(-scores,axis=1)
        winners=pop[np.arange(3),order[:,0]].copy()
        if j+1==generations:
            break
        elite=pop[0,order[0,:count//4]]
        new=np.tile(elite,(4,1))
        new[count//4:]+=random.normal(0,.08,(3*count//4,3))
        # Local adaptation keeps an individual lineage. No selection across
        # the sixteen lineages until the common final evaluation.
        if j==0:
            parent=pop[2].copy()
            prior=scores[2].copy()
        else:
            # The incumbent keeps its observed score. Never grant an extra
            # generation of evaluation to the individual adaptation control.
            parent=np.where((scores[2]>prior)[:,None],pop[2],parent)
            prior=np.maximum(prior,scores[2])
        pop=np.stack((np.clip(new,0,1),random.random((count,3)),
                      np.clip(parent+random.normal(0,.08,(count,3)),0,1)))
    return winners, curve


def controls():
    stats.controls("H")
    out=world.controls()
    t=world.make("H","check","fixture",40)
    g=np.array([[0.,0.,0.],[0.,0.,0.],[1.,1.,1.]])
    v,_=evaluate(g,t,True)
    assert np.array_equal(v[0],v[1]) and not np.array_equal(v[0],v[2])
    assert np.allclose(evaluate(g,t,True,True)[0][:,:,:4],v[:,:,:4])
    return dict(**out,twins=True,live_mutation=True,pre_reversal_identical=True)


def measure(phase):
    ns,nb,w=dimensions(phase)
    table=[]
    history=[]
    report=["## Does selection improve the first decision?", "",
            "The comparison uses 16 candidates, eight generations and eight training lifetimes "
            "per generation. Fitness is time in band less action, observation, elapsed and barrier costs. "
            "Positive differences favor selection over random search. Intervals cross population seeds and world blocks.", "",
            "| Physics | Test | Selected | Random | Local | First-step advantage and 95% interval |",
            "|---|---|---:|---:|---:|---|"]
    for bio in (False,True):
        runs=[fit(phase,rep,bio) for rep in range(ns)]
        history.append([curve for _,curve in runs])
        for graph,steps,flip in (("topology",8,False),("roles",8,False),("topology",16,True)):
            t=world.make("H",phase,graph,nb*w,steps=steps)
            scores=[evaluate(model,t,bio,flip) for model,_ in runs]
            y,cost=(np.stack([s[j] for s in scores]) for j in (0,1))
            first=y[:,:,:,0]
            label=graph if not flip else "duration + reversal"
            result=crossed(first[:,0]-first[:,1],"H",phase,str(bio)+label)
            trial=dict(world=world.NAMES[int(bio)],test=label,first=first.mean((0,2)),
                       after_practice=y[:,:,:,1:steps//2].mean((0,2,3)),
                       second_half=y[:,:,:,steps//2:].mean((0,2,3)),cost=cost.sum(3).mean((0,2)),
                       by_step=y.mean((0,2)),lead=result)
            table.append(trial)
            left=" | ".join(f"{x:.5f}" for x in trial["first"])
            report.append(f"| {trial['world']} | {label} | {left} | {result['mean']:.5f} "
                          f"[{result['interval'][0]:.5f}, {result['interval'][1]:.5f}] |")
    report+=["","Later practice and post-reversal scores are filed separately. The parameter search "
             "is restricted to a supplied control family. Only the first decision tests initial preparedness."]
    return dict(units={"H-inherit":"small population comparison"},settings=[16,8,8],populations=ns,
                table=table,training=history,report=report,opportunities=dict(
                enriched=.5,unfiltered=float((t.initial[:,0]<-1.25).mean())))


def verify(z):
    assert len(z["table"])==6 and z["settings"]==[16,8,8]
    for r in z["table"]:
        stats.check_crossed(r["lead"])
        assert abs(r["first"][0]-r["first"][1]-r["lead"]["mean"])<1e-10
        assert np.allclose(np.array(r["by_step"])[:,0],r["first"],atol=1e-10,rtol=0.)
    return dict(first_reconstructed=True,heldout=True,replicates=z["populations"])
