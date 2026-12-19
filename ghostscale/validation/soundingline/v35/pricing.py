"""Value of prepaying for cleaner observations under constrained feedback."""
from time import monotonic
import numpy as np
from . import world, stats

GRID = ((5,8,.5),(5,8,.25),(5,8,1.),(3,8,.5),(9,8,.5),(5,4,.5),(5,16,.5))
FEES = (.01,.05,.10,.20)


def costs(t, bio, sd):
    if sd < 0:
        raise ValueError("negative noise")
    n,d = t.initial.shape
    a = world.transition_matrix(d,bio,t.graph)
    inv = np.linalg.solve(t.motor@t.motor.T+.1*np.eye(d),t.motor)
    x = np.broadcast_to(t.initial,(12,n,d))
    gain = np.tile(np.arange(6)*.15,2)[:,None,None]
    noise = np.repeat([2*sd,sd],6)[:,None,None]
    totals = np.zeros((12,n))
    out = []
    for step,(e,s) in enumerate(zip(t.innovation,t.sensor),1):
        y = x + noise*s
        act = -gain*((y-np.clip(y,-.25,.25))@inv)
        x,loss,_ = world.step(x,act,a,t.motor,e,t.reversible,bio)
        totals += loss
        if step in (4,8,16):
            out.append(totals.copy())
    return np.stack(out)


def controls():
    checks = world.controls()
    stats.controls("pricing")
    t = world.make("price","check","train",40,steps=16)
    c = costs(t,True,0.)
    assert np.array_equal(c[:,:6],c[:,6:])
    noisy = costs(t,True,1.)
    assert np.array_equal(noisy[:,0],noisy[:,6])
    assert np.mean(noisy[1,3]!=noisy[1,9])>=.25
    expected = world.roll(t,True,lambda y,k,u:np.zeros((len(y),8)))["cost"]
    assert np.max(abs(noisy[-1,0]-expected)) < 1e-10
    try:
        costs(t,False,-.5)
    except ValueError:
        return dict(**checks,negative_rejected=True)
    raise AssertionError("invalid sensor")


def comparison(fit, test, j, price):
    score = fit[:,j]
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
            fit = np.stack([costs(world.make("price","fit-"+phase,"training",
                           40 if phase=="pilot" else 256,d,m,16,rep=j),bio,sd) for j in range(ns)])
            for graph in ("topology","roles"):
                test = np.stack([costs(world.make("price",phase,graph,b*w,d,m,16,rep=k),bio,sd)
                                 for k in range(count)])
                for j,h in enumerate((4,8,16)):
                    for fee in FEES:
                        a,c,buy = comparison(fit,test,j,fee)
                        delta = a-c
                        key = [d,m,sd,bio,graph,h,fee]
                        rows.append(dict(d=d,m=m,sd=sd,world=world.NAMES[int(bio)],graph=graph,h=h,price=fee,
                                         buy=buy.mean(), baseline=a.mean(), flexible=c.mean(),
                                         layouts=delta.mean((1,2)), harm=(delta<0).mean(),
                                         gain=stats.crossed(delta.mean(0),"price",phase,key)))
        if idx==0 and (monotonic()-start)*len(GRID)>480:
            raise RuntimeError("shrink breadth before admission")
    return dict(rows=rows,layouts=count,opportunities=dict(enriched=1.,
                unfiltered=float(np.mean(fit[:,1,9]<fit[:,1,3]))))


def verify(z):
    assert len(z["rows"]) == 7*2*2*3*4
    for i,r in enumerate(z["rows"]):
        stats.check_crossed(r["gain"])
        assert len(r["layouts"]) == z["layouts"]
        assert abs(np.mean(r["layouts"])-r["gain"]["mean"]) < 1e-10
        assert abs(r["baseline"]-r["flexible"]-r["gain"]["mean"]) < 1e-10
        if i%4:
            assert r["buy"]<=z["rows"][i-1]["buy"]
        if not r["buy"]:
            assert abs(r["gain"]["mean"])<1e-10
    return dict(rebuilt=True,monotonic_purchase=True,empty=True)
