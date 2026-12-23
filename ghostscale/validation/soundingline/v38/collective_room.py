"""This is a demonstration in a made world, not evidence about people."""
from functools import lru_cache
from itertools import permutations
import numpy as np
from scipy.optimize import linear_sum_assignment
from .design import require
from .stats import means,summary

ARMS=("unmediated-room","pairwise-mediator","public-cycle-mediator","collective-room-mediator")
ROOMS=50


def gains(weights,pledge):
    values=weights[:,pledge]
    return values-values.diagonal()[:,None]


def solve(value,pair=False):
    """One pledged unit per seat. An assignment decomposes into disjoint cycles."""
    n=len(value)
    utility=np.where(value>=0,np.log1p(np.maximum(value,0)),-1e6)
    # Tiny deterministic priority resolves equal Nash products without changing any point.
    utility-=1e-7*np.arange(n)[None,:]/(n+1.)**np.arange(1,n+1)[:,None]
    if not pair or n==2:
        return linear_sum_assignment(-utility)[1]
    @lru_cache(None)
    def match(left):
        if not left:
            return 0.,()
        i,*others=left
        rest=tuple(others)
        price,edges=match(rest)
        for j in others:
            v=utility[i,j]+utility[j,i]-utility[i,i]-utility[j,j]
            if v<=0:
                continue
            score,chosen=match(tuple(k for k in others if k!=j))
            if v+score>price:
                price,edges=v+score,chosen+((i,j),)
        return price,edges
    result=np.arange(n)
    for i,j in match(tuple(result))[1]:
        result[i],result[j]=j,i
    return result


def speech(cost,loss,pressure,friction):
    return (loss>0)&(cost*pressure>loss*friction)


def exact():
    out=[]
    for n in (3,4):
        weights=np.array([[5,6,4,3],[4,5,6,3],[6,4,5,3],[3,4,5,6]])[:n]
        # Three units per issue. Extra stock is fixed and cancels under every trade.
        g=gains(weights,np.arange(n))
        pairs=[]
        legal=[]
        for order in permutations(range(n)):
            delta=g[np.arange(n),order]
            if (delta>=0).all() and delta.sum()>0:
                legal.append(order)
                if np.sum(delta>0)==2:
                    pairs.append(order)
        expected=tuple([1,2,0]+([3] if n==4 else []))
        require(not pairs and legal==[expected] and tuple(solve(g))==expected and
                np.array_equal(solve(g,True),np.arange(n)),"M0 enumeration")
        out.append(dict(n=n,legal=legal,pairwise=len(pairs),change=g[np.arange(n),expected]))
    # The reverse proposal costs seats 2 and 3 one point each. Silence looks like consent.
    hidden=speech(1.5,np.ones(2),np.array([1.,1.]),np.ones(2))
    projected=np.where(hidden,0.,-1.)
    require(hidden.all() and np.array_equal(projected+1,[1.,1.]),"M0 public")
    return dict(rooms=out,public=projected,error=projected+1,cost=1.5)


def transcript(c,g,pledge,rng):
    n=len(g)
    rows=np.arange(n)
    order=rng.permutation(n)
    # First four rounds give each speaker an opportunity to describe one issue.
    # The last two repeat a random issue. Agents can only object to their own loss.
    sequence=np.r_[rng.permutation(4),rng.integers(4,size=2)]
    reported=g.copy()
    seat=np.zeros(n,dtype=bool)
    seat[order[:c.get("honest",n)]]=True
    seen=np.zeros_like(g,dtype=bool)
    silence=np.zeros_like(seen)
    latency=np.zeros_like(g)
    objections=np.zeros(n)
    memory=np.zeros(n,dtype=int)
    proposal=rows.copy()
    turns=np.zeros(5,dtype=int)
    views=np.zeros((n,n,n))
    errors=[]
    compressed=n*(n-1)//2>4
    for j,issue in enumerate(sequence):
        speaker=order[j%n]
        offer=np.roll(order,-1)
        proposal[order]=offer
        # A private actor sees a focal pitch and a compressed norm above four edges.
        public=1.
        history=[]
        for pos,who in enumerate(np.roll(order,-j)):
            target=pledge==issue
            visible=target&(rows!=who)
            val=g[who,visible]
            belief=np.mean(views[who,rows!=who]>=0)
            norm=.5*belief+.5*(public/(1+len(history)) if compressed else
                              (np.mean(history) if history else 1.))
            pressure=.55+.45*norm if compressed else .35+.35*norm
            # Elicit a full ranking over offered issues, with delays only in public speech.
            cost=max(0.,float(-val.min())) if len(val) else 0.
            hide=bool(speech(c["c"],cost,pressure,rng.uniform(.45,1.25)))
            claim=val.copy()
            if hide:
                claim[:]=1.
            if not seat[who] and not memory[who]:
                claim=np.where(val==0,0.,claim-1.)
            passed=bool(hide or rng.random()<.12)
            latency[who,visible]=float(passed)*rng.uniform(.05,.35)+float(hide)*rng.uniform(.25,1.)
            silence[who,visible]=passed
            reported[who,visible]=claim
            seen[who,visible]=True
            signal=1 if hide or not len(val) or val.min()>=0 else 0
            turns[0 if who==speaker else 4 if passed else 2 if not signal else 3 if pos==1 else 1]+=1
            public+=signal
            history.append(signal)
            if c.get("memory",0) and not seat[who] and len(val) and (val<0).any() and rng.random()<.55:
                memory[who]=6
        memory=np.maximum(0,memory-1)
        # The matrix is a decoded view. Only a norm and one focal pitch survive compression.
        for who in rows:
            if compressed:
                norm=reported[rows!=who].mean(0)
                views[who]=norm
                views[who,speaker]=reported[speaker]
            else:
                views[who]=reported
            views[who,who]=g[who]
        errors.append(np.abs(views-g[None]).mean())
        # A final veto is a public act. It can itself be suppressed.
        delta=g[rows,proposal]
        dissent=delta<0
        objections=dissent&~speech(c["c"],-delta,.55 if n<=3 else 1.,rng.uniform(.45,1.25,n))
        if objections.any():
            proposal=rows.copy()
    require((seen|np.eye(n,dtype=bool)).all() and turns.sum()==6*n,"speech coverage")
    return dict(public=reported,delay=latency,passive=silence,proposal=proposal,seat=seat,
                turns=turns,errors=errors,views=views)


def observe(public,delay,passive,noise,threshold):
    """No private input. The offline reader has exactly these four public fields and a cutoff."""
    return passive&(delay+noise>threshold)&(public>=0)


def room(c,rng,repair=False,solver=solve):
    n=c["n"]
    rows=np.arange(n)
    weights=np.array([rng.permutation([6.,5.,4.,3.]) for _ in rows])
    if c["world"]=="identical":
        weights[:]=weights[0]
    pledge=rng.integers(4,size=n)
    g=gains(weights,pledge)
    s=transcript(c,g,pledge,rng)
    report=s["public"]
    signal=observe(report,s["delay"],s["passive"],0.,.20 if repair else .35)
    # One structured response supplies only the requested coordinates.
    checked=report.copy()
    checked[signal]=g[signal]
    offline=c["world"]=="observer"
    if offline:
        # No private query for M3, even for the fourth policy.
        checked=report.copy()
    actions=np.stack([s["proposal"],solver(report,True),solver(report),solver(checked)])
    require((np.sort(actions,axis=1)==rows).all(),"inventory")
    realized=g[rows,actions]
    total=realized.sum(1)
    violation=(realized<0).any(1)
    # Calm reversal cancels the whole trade. Extra demand is one point of outside option.
    approve=(realized>=0).all(1)
    require(np.array_equal(~violation,approve),"floor")
    frontier=linear_sum_assignment(np.where(g<0,1e6,-g))[1]
    optimum=g[rows,frontier].sum()
    noise=c.get("noise",0.)*rng.normal(size=g.shape)
    predicts=observe(report,s["delay"],s["passive"],noise,.35)
    wrong=(report!=g)
    voters=s["seat"]
    chosen=realized[-1]
    # Moments retain denominators. A missing type or a room without trade is never imputed.
    group=[chosen[voters].sum(),voters.sum(),chosen[~voters].sum(),(~voters).sum()]
    projected_floor=(report-g).mean(1)
    diagnostics=[np.abs(report-g).sum()/(n*(n-1)),float(np.abs(projected_floor).mean()),
                 (predicts&wrong).sum(),wrong.sum(),(predicts&~wrong).sum(),
                 n*(n-1)-wrong.sum(),int(signal.any() and not offline),
                 (total[0]<optimum)*1.,(optimum-total[0]),optimum,*group]
    # Evaluate a public reconstruction against each decoded projection, including
    # compression errors outside the set of speakers who actually hid a veto.
    inferred=np.where(predicts,-1.,report)
    external=rows[None,:,None]!=rows[:,None,None]
    possible=external&(rows[None,:,None]!=rows[None,None,:])
    actual=(np.abs(s["views"]-g[None])>1e-9)&possible
    flags=(np.abs(s["views"]-inferred[None])>1e-9)&possible
    projection=[(actual&flags).sum(),actual.sum(),(flags&~actual).sum(),(possible&~actual).sum(),
                (np.abs(inferred[None]-g[None])*possible).sum(),possible.sum()]
    return np.r_[total,violation,approve,diagnostics,s["turns"],s["errors"],projection]


def panel(c,rng,resample,repair=False,n=ROOMS,solver=solve):
    x=np.stack([room(c,rng,repair,solver) for _ in range(n)])
    total=x[:,:4]
    v=x[:,4:8]
    baseline=18*c["n"]
    diffs=np.stack([total[:,3]-total[:,2],total[:,3]-total[:,1],total[:,2]-total[:,1],
                    total[:,3]-total[:,0]],axis=1)/baseline
    # Public and collective results after reversal are separately available.
    values=np.column_stack((diffs,total/ baseline,v,1-v,(total*(1-v))/baseline))
    interval=summary(values.mean(0),means(values,resample))
    delta=total[:,[3,3,2,3]]-total[:,[2,1,1,0]]
    return dict(estimate=interval,calls=((50*delta.sum(0)>=baseline*n)&
                (interval["low"][:4]>1e-12)).astype(int),raw=x,baseline=baseline,
                counts=x[:,12:].sum(0),max_spread=np.ptp(total,axis=1).max(),
                tie=(50*abs(delta[:,:3].sum(0))<=baseline*n).all())
