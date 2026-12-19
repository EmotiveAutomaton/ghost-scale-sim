"""Use training means for the original price comparison. Keep failed code intact."""
import numpy as np
from . import pricing, stats, world
from .pricing import costs, GRID, FEES, verify


def controls():
    checks = pricing.controls()
    fit = np.full((2,3,12,4),9.)
    fit[:,:,0] = [0,8,8,8]
    fit[:,:,1] = 5.
    fit[:,:,6] = 4.
    a,c,buy = comparison(fit,fit,0,.2)
    assert buy.all() and np.all(a==5) and np.all(c==4.2)
    assert not comparison(fit,fit,0,2.)[2].any()
    return dict(**checks, training_mean=True)


from time import monotonic


def comparison(fit, test, j, price):
    score = fit[:,j].mean(-1)
    base = score[:,:6].argmin(1)
    improved = score[:,6:].argmin(1)+6
    ix = np.arange(len(base))
    buy = score[ix,base]-score[ix,improved] > price
    chosen = np.where(buy,improved,base)
    held = test[:,j]
    without = held[:,base]
    with_choice = held[:,chosen]+price*buy[None,:,None]
    return without, with_choice, buy


def measure(phase):
    ns,b,w = stats.dimensions(phase)
    count = 1 if phase=="pilot" else 12
    rows = []
    start = monotonic()
    for idx,(d,m,sd) in enumerate(GRID):
        for bio in (False,True):
            fit = np.stack([costs(world.make("price-r1","fit-"+phase,"training",
                           40 if phase=="pilot" else 256,d,m,16,rep=j),bio,sd) for j in range(ns)])
            for graph in ("topology","roles"):
                test = np.stack([costs(world.make("price-r1",phase,graph,b*w,d,m,16,rep=k),bio,sd)
                                 for k in range(count)])
                for j,h in enumerate((4,8,16)):
                    for fee in FEES:
                        a,c,buy = comparison(fit,test,j,fee)
                        delta = a-c
                        key = [d,m,sd,bio,graph,h,fee]
                        rows.append(dict(d=d,m=m,sd=sd,world=world.NAMES[int(bio)],graph=graph,h=h,price=fee,
                                         buy=buy.mean(), baseline=a.mean(), flexible=c.mean(),
                                         layouts=delta.mean((1,2)), harm=(delta<0).mean(),
                                         gain=stats.crossed(delta.mean(0),"price-r1",phase,key)))
        if idx==0 and (monotonic()-start)*len(GRID)>480:
            raise RuntimeError("shrink breadth before admission")
    return dict(rows=rows,layouts=count,opportunities=dict(enriched=1.,
                unfiltered=float(np.mean(fit[:,1,9]<fit[:,1,3]))))
