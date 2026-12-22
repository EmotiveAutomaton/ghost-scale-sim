"""This is a demonstration in a made world, not evidence about people."""
from itertools import product

import numpy as np
from numba import njit

from .base import require, stream
from .mechanics import ORDERS, split_table

SHARES = (0., .25, .5, .75, 1.)
MEMORY = (0, 1, 5, 20)


def cells(users=24):
    require(users in (24,48), "user count")
    for share, m in product(SHARES, (0,) if users == 48 else MEMORY):
        yield dict(world="random", users=users, share=share, memory=m)
    if users == 24:
        for world, share in product(("common","opposite"), SHARES):
            yield dict(world=world, users=24, share=share, memory=0)
        yield dict(world="labels", users=24, share=.5, memory=0)


def payoffs():
    # Axes are seat, true preference, own submitted order and other order.
    splits = split_table()
    return np.einsum("sabg,tg->stab", np.stack((splits,3-splits.transpose(1,0,2))), ORDERS)


def draw(cell, g, rounds=200):
    n = cell["users"]
    world = cell["world"]
    require(n%2==0 and world in ("random","common","opposite","labels"), "panel")
    truth = g.integers(0,6,n)
    mediators = g.permutation(n)<round(n*cell["share"])
    if world=="common":
        truth[:] = truth[0]
    if world=="opposite":
        groups = g.permutation(n).reshape(2,-1)
        first = truth[0]
        truth[groups[0]] = first
        truth[groups[1]] = np.flatnonzero((ORDERS == (8-ORDERS[first])).all(1))[0]
        left,right = [g.permuted(np.tile(x,(rounds,1)),axis=1) for x in groups]
        swap = g.random(left.shape)<.5
        seats = np.stack((np.where(swap,left,right),np.where(swap,right,left)),2)
    else:
        seats = g.permuted(np.tile(np.arange(n),(rounds,1)),axis=1).reshape(rounds,-1,2)
    require(np.all(np.sort(seats.reshape(rounds,-1),1)==np.arange(n)), "matching")
    return truth, mediators, seats, g.random((rounds,n))<.25


@njit(cache=False)
def play(truth, label, seats, reveals, table, memory, null):
    n = len(truth)
    totals = np.zeros(n, dtype=np.int64)
    short = np.zeros(n, dtype=np.int64)
    history = np.zeros((n,6), dtype=np.int64)
    known_until = np.full(n,-1,dtype=np.int64)
    games = np.zeros((2,2), dtype=np.int64)
    gross = np.zeros((2,2), dtype=np.int64)
    rejected = 0
    errors = 0
    submitted = truth.copy()
    for j in range(len(seats)):
        for i in range(n):
            choice = truth[i]
            if not null and not label[i]:
                # ORDERS descends lexicographically. Truth wins any tie at the top.
                for k in range(5,-1,-1):
                    if history[i,k]>history[i,choice]:
                        choice = k
            submitted[i] = choice
        for pair in seats[j]:
            u,v = pair[0],pair[1]
            refuse = ((label[u] and known_until[v]>=j) or
                      (label[v] and known_until[u]>=j))
            rejected += int(refuse)
            for seat in range(2):
                i,other = pair[seat],pair[1-seat]
                active = int(label[i])
                rival = int(label[other])
                points = 18
                if not refuse:
                    t,own,theirs = truth[i],submitted[i],submitted[other]
                    points = table[seat,t,own,theirs]
                    for k in range(6):
                        history[i,k] += table[seat,t,k,theirs]
                    if own!=t:
                        errors += 1
                        if reveals[j,i]:
                            known_until[i] = j+memory
                totals[i] += points
                short[i] += int(points<18)
                games[active,rival] += 1
                gross[active,rival] += points
    return totals,short,games,gross,rejected,errors


def panel(cell,split,rep):
    g = stream("H", split, cell, "matches", rep)
    truth, label, seats, reveals = draw(cell,g)
    null = cell["world"]=="labels"
    totals,short,games,gross,refused,errors = play(truth,label,seats,reveals,payoffs(),cell["memory"],null)
    require(games.sum()==len(truth)*200 and np.array_equal(games,games.T) and
            gross.sum()==totals.sum() and np.all(short<=200) and
            (cell["memory"] or not refused), "panel totals")
    require(cell["world"]!="common" or totals.sum()==18*len(truth)*200, "common order")
    null_ci = None
    if null:
        require(not errors and not refused, "truthful null")
        resample = stream("H",split,cell,"whole-users",rep)
        means = [resample.choice(totals[mask],(2000,mask.sum())).mean(1)/200
                 for mask in (label,~label)]
        null_ci = np.quantile(means[0]-means[1],[.025,.975])
    return dict(truth=truth,mediators=label,totals=totals,short=short,games=games,gross=gross,
                refused=refused,misstated=errors,null_ci=null_ci)


def summarize(cell,split,rows):
    require(len(rows)==200,"panel denominator")
    lab = np.array([r["mediators"] for r in rows],bool)
    scores = np.array([r["totals"] for r in rows])/200
    short = np.array([r["short"] for r in rows])/200
    require(lab.shape==scores.shape==short.shape==(200,cell["users"]) and
            np.all(lab.sum(1)==round(cell["share"]*cell["users"])), "population")
    def group(x,mask):
        return x[mask].reshape(len(rows),-1).mean(1) if mask.any() else None
    a,b = group(scores,lab),group(scores,~lab)
    result = dict(joint=float(2*scores.mean()),mediating=None,partisan=None,
                  short_m=None,short_p=None,temptation=None,limits=None,within=None)
    if a is not None:
        result.update(mediating=a.mean(),short_m=group(short,lab).mean())
    if b is not None:
        result.update(partisan=b.mean(),short_p=group(short,~lab).mean())
    games = np.sum([r["games"] for r in rows],0)
    gross = np.sum([r["gross"] for r in rows],0)
    require(games.sum()==scores.size*200 and gross.sum()==round(scores.sum()*200),"games")
    if games[0,1] and games[1,1]:
        result["temptation"]=gross[0,1]/games[0,1]-gross[1,1]/games[1,1]
    if a is not None and b is not None:
        g=stream("H",split,cell,"whole-panels",0)
        ci=np.quantile(g.choice(a-b,(2000,200)).mean(1),[.025,.975])
        result.update(limits=ci,within=bool(ci[0]>-.02*b.mean()))
    if cell["world"]=="labels":
        ci=np.asarray([x["null_ci"] for x in rows])
        require(ci.shape==(200,2) and np.all(ci[:,0]<=ci[:,1]),"label intervals")
        count=int(((ci[:,0]>0)|(ci[:,1]<0)).sum())
        result.update(false_calls=count,passed=count<=20)
    return result


def tipping(rows):
    result={}
    for m in MEMORY:
        xs={c["share"]:r for c,r in rows if c["world"]=="random" and c["memory"]==m}
        require(set(xs)==set(SHARES),"shares missing")
        result[str(m)]=next((s for s in SHARES if xs[s]["within"]),None)
    return result
