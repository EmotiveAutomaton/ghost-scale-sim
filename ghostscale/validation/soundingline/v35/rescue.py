"""A learned memory intervention with exact support and preserved sufficient belief."""
import numpy as np
from . import stats


def models(phase, stay, nseed):
    weights = []
    for j in range(nseed):
        gen = stats.rng("rescue", "fit-"+phase, stay, "chains", j)
        y = gen.choice([-1,1], size=8192)
        votes = []
        for t in range(4):
            if t:
                y = y*np.where(gen.random(len(y)) < stay, 1, -1)
            votes.append(y*np.where(gen.random(len(y)) < .75, 1, -1))
        a = np.column_stack([np.ones(len(y)), *votes])
        weights.append(np.linalg.lstsq(a, (y+1)/2, rcond=None)[0])
    return np.stack(weights)


def support(count):
    if not np.isin(count, [1,2]).all():
        raise ValueError("no distinct matched donor")
    return np.where(count[:,None,None] == 1, 1, -1)*(2*np.eye(3)[None]-1)


def decide(p, last, vote, q, released):
    ask = (p >= .15) & (p <= .85) & released
    yes = q*(vote == last) + (1-q)*np.where(vote == 1,.75,.25)
    no = q*(vote == last) + (1-q)*np.where(vote == 1,.25,.75)
    den = p*yes+(1-p)*no
    assert np.all(den > 0)
    post = np.where(ask, p*yes/den, p)
    return np.where(post > .85, 1, np.where(post < .15, -1, 0)), ask


def controls():
    stats.controls("rescue")
    c = np.array([1,2])
    assert np.array_equal((support(c)>0).sum(2), np.repeat(c[:,None],3,axis=1))
    x = np.array([.75,.25])
    last = np.array([1,-1])
    assert np.all(decide(x,last,last,1,True)[0] == 0)
    assert np.all(decide(x,last,last,0,True)[0] == last)
    try:
        support(np.array([0,3]))
    except ValueError:
        return dict(live=True, copy_empty=True, unmatched_rejected=True)
    raise AssertionError("donor support")


def measure(phase):
    ns,b,w = stats.dimensions(phase)
    n = b*w
    g = stats.rng("rescue",phase,"held","clones")
    count = g.integers(1,3,n)
    pool = support(count)
    last = g.choice([-1,1],n)
    index = g.integers(3,size=n)
    random = (index+g.integers(1,3,n))%3
    odds = 3.**(2*(count+(last>0))-4)
    exact = odds/(1+odds)
    target = np.where(g.random(n)<exact,1,-1)
    fresh = target*np.where(g.random(n)<.75,1,-1)
    uniform = g.random(n)
    natural = (g.random((10000,3)) < .75).sum(1)
    rows = []
    for stay in (.2,.6,.95):
        fit = models(phase,stay,ns)
        current = fit[:,0,None]+fit[:,4,None]*last
        memory = np.einsum("nkd,sd->snk",pool,fit[:,1:4])
        original = memory[:,np.arange(n),index]
        dist = abs(memory-original[:,:,None])
        dist[:,np.arange(n),index] = -1
        far = np.take_along_axis(memory,dist.argmax(2)[:,:,None],2)[:,:,0]
        donor = memory[:,np.arange(n),random]
        for q in (0.,.1,.16,.2,.5,1.):
            vote = np.where(uniform<q,last,fresh)
            for release in (False,True):
                exact_action, _ = decide(exact,last,vote,q,release)
                results = {}
                for label,field in (("original",original),("far",far),("random",donor),("restored",original.copy())):
                    act, ask = decide(np.clip(field+current,.001,.999),last,vote,q,release)
                    if label == "original":
                        baseline = act
                    diff = (act != baseline).astype(float)
                    if label == "far":
                        targeted = diff
                    if label == "random":
                        net = targeted-diff
                    reward = np.where(act==0,.85,(act==target).astype(float))-.002*ask
                    assert np.array_equal((-act == -target),(act == target))
                    results[label] = dict(change=diff.mean(), stop=1-ask.mean(), payoff=reward.mean(),
                                          disagree=np.mean(act != exact_action))
                for k in range(3):
                    recomputed = 1/(1+3.**(-pool[:,k].sum(1)-last))
                    assert np.allclose(recomputed,exact,atol=1e-12)
                    assert np.array_equal(decide(recomputed,last,vote,q,release)[0],exact_action)
                rows.append(dict(stay=stay,q=q,released=release,arms=results,
                                 excess=stats.crossed(net,"rescue",phase,[stay,q,release])))
    return dict(rows=rows,n=n,opportunities=dict(enriched=1.,unfiltered=np.isin(natural,[1,2]).mean()))


def verify(z):
    assert len(z["rows"]) == 36
    for r in z["rows"]:
        arms = r["arms"]
        stats.check_crossed(r["excess"])
        assert arms["original"] == arms["restored"]
        assert abs(arms["far"]["change"]-arms["random"]["change"]-r["excess"]["mean"]) < 1e-10
        if not r["released"]:
            assert all(x["stop"] == 1 for x in arms.values())
    return dict(restore=True, paired=True, belief_identical=True)
