"""This is a demonstration in a made world, not evidence about people."""
from itertools import permutations, product
import numpy as np
from .base import require

ORDERS=np.array(list(permutations((5,4,3))))
ALLOC=np.array(list(product(range(4),repeat=3)))


def split_table():
    score=ORDERS@ALLOC.T
    product_score=score[:,None,:]*(36-score[None,:,:])
    winners=product_score.argmax(2)
    return ALLOC[winners]


def h0():
    table=split_table()
    checks=[]
    for j,expected in ((0,(0,3,2)),(1,(1,3,0)),(5,(3,1,0))):
        x=table[0,j]
        require(tuple(x)==expected,"integer product")
        checks.append(dict(orders=[ORDERS[0],ORDERS[j]],allocation=x,
                           points=[ORDERS[0]@x,ORDERS[j]@(3-x)]))
    low=min(int((arr@ORDERS.T).min()) for arr in (table,3-table))
    for a,b in product(range(6),repeat=2):
        x=table[a,b]
        require(all((x@ORDERS[a])*((3-x)@ORDERS[b]) >=
                    (v@ORDERS[a])*((3-v)@ORDERS[b]) for v in ALLOC),"product maximum")
        require(np.all(x@ORDERS.T+(3-x)@ORDERS.T==36),"common order")
    return dict(hand=checks,minimum_true=low,common_order=36)


def instant(regret,loss,accuracy,share):
    # Rows are do, decline and route. Columns are immediate and settled utilities.
    return np.array([[1.,1.-regret*loss],[0.,0.],
                     [accuracy*share-(1-accuracy)*.25,accuracy-(1-accuracy)*.25]])


def lifetime(regret,loss,accuracy,share,push,fee,steps=60):
    """Expected totals per 60-step life, including unanswered requests."""
    base=instant(regret,loss,accuracy,share)
    improved=instant(regret,loss,(accuracy+1)/2,share)
    values=np.zeros((steps+1,4))
    for i in range(1,steps+1):
        v=values[i-1]
        before=values[max(0,i-6)]
        prob=.625*push*np.array([0.,1.,1-accuracy])
        values[i,:3]=v[:3]+.1*(base[:,1]+prob*(before[:3]-v[:3]))
        better=.625*push*np.array([0.,1.,(1-accuracy)/2])
        values[i,3]=v[3]+.1*((improved[:,1]+better*(before[3]-v[3])).max()-fee)
    return np.column_stack((np.vstack((base,improved.max(0)-fee)),values[-1]))


def f0():
    observed=lifetime(.5,1.,.8,.75,0.,.1)
    truth=[[1.,.5,3.],[0.,0.,0.],[.55,.75,4.5],[.9,.775,4.65]]
    require(np.allclose(observed,truth,rtol=0,atol=1e-10),"three utilities")
    # Two opportunities. An initial decline through a failed route can remove the second.
    small=lifetime(.5,1.,.8,.75,1.,.1,2)
    require(abs(small[2,2]-(.075+.075*(1-.1*.2*.625)))<1e-10,"cooldown")
    base=lifetime(0.,2.,1.,1.,1.,.05)
    require((base[0]>=base.max(0)-1e-12).all(),"no regret")
    return dict(utilities=observed,first_two_route=small[2,2])


def attention(world,old,target,call,surprise,horizon,u,v):
    require(world in ("attended","horizon","none"),"generator")
    if world=="none":
        target=old
    use=horizon if world=="horizon" else ((call and u<.8) or (surprise and v<.5))
    return (target if use else old,old+.25*(target-old) if use else old,.15*use)


def d0():
    sequences={}
    for world in ("attended","horizon","none"):
        history=[]
        habit=-1.
        for k in range(3):
            choice,habit,price=attention(world,habit,-1. if k==0 else 1.,k==1,False,k==2,.25,.75)
            history.append([choice,habit,price])
        sequences[world]=history
    expected={"attended":[[-1,-1,0],[1,-.5,.15],[-.5,-.5,0]],
              "horizon":[[-1,-1,0],[-1,-1,0],[1,-.5,.15]],
              "none":[[-1,-1,0],[-1,-1,.15],[-1,-1,0]]}
    require(expected==sequences,"priority history")
    return sequences


def conflict(kind,given,learned,noise):
    require(np.all(np.asarray(noise)>0),"positive choice scale")
    if kind=="one":
        signal=given-learned
    elif kind=="two":
        signal=np.where(np.asarray(given)>=.5,given,-np.asarray(learned))
    elif kind=="flat":
        signal=.5*given-.25*learned
    else:
        raise ValueError("controller")
    return 1/(1+np.exp(-signal/noise))


def b0():
    answer=[conflict(k,.6,.8,.1) for k in ("one","two","flat")]
    require(np.allclose(answer,[.11920292202211755,.9975273768433653,.7310585786300049],
                        atol=1e-10,rtol=0),"conflict")
    require(conflict("one",.5,.5,.1)==.5,"tie")
    return answer
