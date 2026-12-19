"""Larger independent H populations, common tapes and first-step reconstruction."""
import numpy as np
from . import h, stats, world


def first(t, models, bio):
    y = t.initial+t.sensor[0]
    scale = .2+.8*models[:,1,None,None]
    intent = -scale*(y-np.clip(y,-.25,.25))
    u = np.linalg.lstsq(t.motor,intent.reshape(-1,5).T,rcond=None)[0].T.reshape(len(models),len(y),8)
    dx = u@t.motor.T
    if bio:
        dx[:,:,1] = np.where(t.reversible & (abs(dx[:,:,1])>.25),dx[:,:,1],0)
    free = t.initial*(np.array([.95,.55,.95,.55,.95]) if bio else .85)
    if t.graph == "topology":
        free[:,1:] += .06*t.initial[:,:-1]
    x = free+dx+t.innovation[0]
    return (abs(x)<=.25).mean(-1)-.02-.05*(u*u).sum(-1)-8*(bio & (x[:,:,0]<-1.25))


def controls():
    checks = h.controls()
    t = world.make("expand","check","topology",40)
    g = np.array([[.5,.5,.1],[0,.5,1.],[.2,.9,.6]])
    for bio in (False,True):
        test = first(t,g,bio)
        assert np.array_equal(test[0],test[1])
        assert abs(test-h.evaluate(g,t,bio)[0][:,:,0]).max() < 1e-10
        assert np.mean(test[0]!=test[2]) >= .25
    return dict(**checks, matched_attention=True, first_principles=True)


def measure(phase):
    ns,b,w = stats.dimensions(phase)
    layouts = 1 if phase=="pilot" else 12
    rows = []
    for bio in (False,True):
        winners = np.stack([h.fit("expanded-"+phase,j,bio,32,16,16)[0] for j in range(ns)])
        agents = winners.reshape(-1,3)
        for graph in ("topology","roles"):
            accum = []
            err = []
            for k in range(layouts):
                t = world.make("expand",phase,graph,b*w,steps=16,rep=k)
                ordinary, _ = h.evaluate(agents,t,bio,False)
                flipped, _ = h.evaluate(agents,t,bio,True)
                assert np.array_equal(ordinary[:,:,:8],flipped[:,:,:8])
                err.append(np.max(abs(first(t,agents,bio)-ordinary[:,:,0])))
                accum.append(np.stack([ordinary[:,:,0],ordinary[:,:,1:8].mean(2),flipped[:,:,8],
                                       flipped[:,:,9:].mean(2),ordinary[:,:,8],ordinary[:,:,9:].mean(2)]))
            panel = np.stack(accum).reshape(layouts,6,ns,3,b*w)
            y = panel.mean(0)
            first_step = y[0]
            desc = dict(first=first_step.mean((0,2)), practice=y[1].mean((0,2)),
                        surprise=(y[2]-y[4]).mean((0,2)), recovery=(y[3]-y[5]).mean((0,2)))
            rows.append(dict(world=world.NAMES[int(bio)],graph=graph,mean=desc,max_error=max(err),
                        by_layout=panel[:,0].mean((1,3)),
                        gains={label:stats.crossed(first_step[:,0]-first_step[:,i],"expand",phase,[bio,graph,i])
                               for i,label in ((1,"random"),(2,"local"))}))
    return dict(rows=rows, populations=ns, layouts=layouts, training=[32,16,16],
                opportunities=dict(enriched=1.,unfiltered=np.mean(t.initial[:,0]<-1.25)))


def verify(z):
    assert len(z["rows"])==4 and z["training"]==[32,16,16]
    for r in z["rows"]:
        assert r["max_error"]<1e-10 and len(r["by_layout"])==z["layouts"]
        avg = np.mean(r["by_layout"],axis=0)
        assert abs(avg-r["mean"]["first"]).max()<1e-10
        for j,k in ((1,"random"),(2,"local")):
            stats.check_crossed(r["gains"][k])
            assert abs(avg[0]-avg[j]-r["gains"][k]["mean"])<1e-10
    return dict(verified=True, first_rebuilt=True, prefix_invariant=True)
