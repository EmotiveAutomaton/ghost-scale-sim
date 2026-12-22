"""This is a demonstration in a made world, not evidence about people."""
import numpy as np

from ..v36.world import observe, physical
from .a import COMMANDS, SCHEDULE, TRANSFERS, requests, tape
from .base import require, stream

PREFIX = (1,2,4,8,16,64)
LENGTHS = (8,16,32,64,128)
ANGLES = (None,0,30,60,90)
SHARES = (0.,.05,.1,.2,.4)


def rotate(x, angle):
    c, s = np.cos(angle), np.sin(angle)
    i, j = x[...,0], x[...,1]
    return np.stack((c*i-s*j,s*i+c*j),axis=-1)


def direct(y, angle, count, inverse):
    direction = rotate(y[...,:2],angle)
    raw = requests(direction,count)@inverse[:2]
    size = np.linalg.norm(raw,axis=-1,keepdims=True)
    require(np.all(size>1.e-14), "undefined action direction")
    return .85*raw/size


def predict(seen, actual, prior):
    """Held prefixes use ridge sufficient statistics through the previous act."""
    x = np.concatenate((seen,np.ones((*seen.shape[:-1],1))),axis=-1)
    result = []
    for n in PREFIX:
        design = x[:n].transpose(1,0,2)
        tx = design.transpose(0,2,1)
        residual = (actual[:n]-prior[:n]).transpose(1,0,2)
        coef = np.linalg.solve(tx@design+.1*np.eye(3),tx@residual)
        pred = prior[n]+np.einsum("ni,nio->no",x[n],coef)
        result.append(((pred-actual[n])**2).sum(-1))
    return np.stack(result)


def stranger(tapes, count, angle, public):
    private, observed, prior, value = [],[],[],[]
    for i in range(65):
        j = i%8
        if j==0:
            t=tapes[i//8]
            x=t["x"]
        y=observe(t,x,0. if j==0 else .5,j,1)
        seen=x[:,:2]+public[i]
        a=direct(y,angle,count,t["inverse"])
        p=direct(seen,0.,count,t["inverse"])
        require(np.allclose((a*a).sum(1),.85**2,atol=1e-12,rtol=0),"action price")
        x,c=physical(x,a,t["M"],t["eps"][j],t["responsive"],1,t["graph"])
        observed.append(seen)
        prior.append(p)
        private.append(a)
        value.append(c+.05*.25)
    return dict(error=predict(np.asarray(observed),np.asarray(private),np.asarray(prior)),
                physical=np.mean(value,axis=0),direct_price=.05*(.85**2+.25))


def a2(tapes,count,population,public):
    require(count in COMMANDS and len(tapes)==9, "stranger roster")
    n=len(tapes[0]["x"])
    a,b=population.uniform(-np.pi/(count or 4),np.pi/(count or 4),(2,n))
    z=public.normal(0.,.5,(65,n,2))
    return dict(shared=stranger(tapes,count,a,z),
                private=stranger(tapes,0,a if count else b,z))


def sectors(y):
    """The four-sector request is used as a cue even in the smooth control."""
    theta=np.pi*(1+2*np.arange(4))/4
    return np.round(-y[:,:2]@np.stack((np.cos(theta),np.sin(theta))),14).argmax(1)


def learner(tapes,count,life,angle,change,feedback,weight=8.):
    require(count in (0,4) and life in LENGTHS and angle in ANGLES and len(tapes)>=life//8,
            "learner roster")
    n=len(tapes[0]["x"])
    require(feedback.shape==(life,n,2),"feedback")
    row=np.arange(n)
    weight=np.broadcast_to(weight,(n,)) if angle is not None else np.zeros(n)
    mass=np.tile(weight[:,None],(1,4)).astype(float)
    theta=np.pi*(1+2*np.arange(4))/4+np.deg2rad(angle or 0.)
    sums=.85*mass[:,:,None]*np.stack([np.cos(theta),np.sin(theta)],1)
    charges=[]
    for i in range(life):
        j=i%8
        if j==0:
            t=tapes[i//8]
            x=t["x"]
        y=observe(t,x,0. if j==0 else .5,j,1)
        active=sectors(y)
        force=sums[row,active]/np.maximum(1.,mass[row,active,None])
        force*=.85/np.maximum(.85,np.linalg.norm(force,axis=1,keepdims=True))
        target=requests(x,count)
        if change and i>=life//2:
            target=-target
        residual=((force-target)**2).sum(1)
        u=force@t["inverse"][:2]
        x,base=physical(x,u,t["M"],t["eps"][j],t["responsive"],1,t["graph"])
        charges.append(np.stack((base,np.full(n,.05*.25),residual),1))
        sums[row,active]+=target+feedback[i]
        mass[row,active]+=1.
    total=np.stack(charges)
    require(np.isfinite(total).all() and total.min()>=0.,"learner costs")
    return dict(components=total.mean(0),step=total.sum(2).mean(1))


def inputs(unit,stage,transfer,fit,block,namespace,life):
    m,b,n,*_=SCHEDULE[stage]
    require(unit in ("A2","A3","A4") and transfer in TRANSFERS and 0<=fit<m and 0<=block<b,
            "held layout")
    layout=dict(transfer=transfer,namespace=namespace,life=life)
    def draw(name,rep):
        return stream("A",unit.lower()+"-"+stage,layout,name,rep)
    g=draw("plant",block)
    return ([tape(g,transfer,n) for _ in range((life+7)//8)],
            draw("population",fit),draw("public",block))


def run_block(unit,stage,transfer,fit,block,namespace,life):
    tapes,pop,public=inputs(unit,stage,transfer,fit,block,namespace,life)
    n=len(tapes[0]["x"])
    if unit=="A2":
        require(life==65,"decision count")
        return {str(k):a2(tapes,k,pop,public) for k in COMMANDS}
    feedback=pop.normal(0.,.1,(life,n,2))
    if unit=="A3":
        return {f"{count}-{angle}-{int(switch)}":
                learner(tapes,count,life,angle,switch,feedback)
                for count in (0,4) for angle in ANGLES for switch in (False,True)}
    require(life==128,"reserve life")
    b=SCHEDULE[stage][1]
    rank=pop.permutation(b*n).reshape(b,n)[block]
    results={}
    for share in SHARES:
        wide=rank<round(share*b*n)
        w=np.where(wide,1.,8.)
        for switch in (False,True):
            result=learner(tapes,4,life,0,switch,feedback,w)
            results[f"{share}-{int(switch)}"]=dict(wide=wide,**result)
    return results


def first_prefix(means):
    x=np.asarray(means)
    require(x.shape==(len(PREFIX),) and np.isfinite(x).all(),"prefix range")
    return PREFIX[np.flatnonzero(x<=x.min()+.02)[0]]


def extra_life(cold,life,seeded):
    require(set(cold)==set(LENGTHS) and life in cold,"length range")
    first=next((n for n in LENGTHS if n>=life and cold[n]<=seeded+.02),None)
    return None if first is None else first-life


def post_change(signed):
    x=np.asarray(signed)
    require(len(x) in (4,8,16,32,64),"post-change life")
    block=x.reshape(-1,min(len(x),8)).mean(1)
    excess=np.flatnonzero(block>.02)
    return dict(through=int((excess[-1]+1)*min(8,len(x))) if len(excess) else 0,
                censored=bool(block[-1]>.02))


def recovery(step):
    require(len(step)==128, "reserve life")
    avg=np.mean(step[:64])
    block=np.asarray(step[64:]).reshape(8,8).mean(1)
    return next((8*(j+1) for j,c in enumerate(block) if c<=avg+.02),None)
