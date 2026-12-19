"""Post-freeze functional queries. Nothing here trains a policy."""
import numpy as np

from . import stats
from .protocol import DOC, digest, read

LOCK = DOC/"DISCOVERY_LOCK.json"
PIN = "3554d1d842242bda01d885c43a9c8a79985b15cb3fd89c83fe4fd1693133d24e"
PROBES = (
    ("FEAR",4,.8,.2), ("RAGE",0,-.15,.15), ("SADNESS",2,.8,.2),
    ("SEEKING",6,0.,.18), ("PLAY",4,.8,.2), ("CARE",1,-.2,.2),
    ("LUST",2,.2,.8), ("PRIDE",2,.2,.8), ("SHAME",1,-.2,.2),
    ("DISGUST",4,.8,.2), ("Verification",6,0.,.18), ("Reopening",2,.2,.8),
    ("Unmatched identity",0,None,None))


def policies():
    if digest(LOCK) != PIN:
        raise ValueError("discovery record mismatch")
    return read(LOCK)["frozen"]["policies"]


def predict(x,coef):
    if x.shape[1]!=8 or len(coef) not in (9,45):
        raise ValueError("wrong feature space")
    y = coef[0]+x@coef[1:9]
    k = 9
    if len(coef)==45:
        for j in range(8):
            for i in range(j,8):
                y += coef[k]*x[:,j]*x[:,i]
                k += 1
    return y


def controls():
    stats.controls("probes")
    policies()
    coef = np.zeros(45)
    coef[1],coef[8] = 1.,-1.
    x = np.zeros((2,8))
    x[1,0] = .2
    assert np.allclose(predict(x,coef),[0,.2])
    try:
        predict(x,np.ones(10))
    except ValueError:
        return dict(archive=True,live=True,empty=True,bad_model_rejected=True)
    raise AssertionError("unregistered model")


def utility(x,weight):
    return x[:,0]+weight*x[:,1]+x[:,2]*x[:,3]-x[:,4]*x[:,5]+x[:,6]-x[:,7]


def measure(phase):
    ns,b,w = stats.dimensions(phase)
    n = b*w
    gen = stats.rng("probes",phase,"new","consequences")
    base = np.tile([0.,0.,.30,.50,.30,.50,0.,.25],(n,1))
    base[:,:2] = gen.uniform(-.25,.25,(n,2))
    base[:,6] = gen.uniform(0,.1,n)
    rows = []
    empty = np.zeros_like(base)
    empty[:,7] = .25
    for model in policies():
        weight = model["weight"]
        for rule in ("quadratic","linear"):
            coeff = np.array(model[rule][:ns])
            def act(x):
                return np.stack([predict(x,c)>0 for c in coeff])
            for name,col,lo,hi in PROBES:
                left,right = base.copy(),base.copy()
                if lo is not None:
                    left[:,col],right[:,col] = lo,hi
                a,d = act(left),act(right)
                delta = d.astype(float)-a
                ref = (utility(right,weight)>0).astype(float)-(utility(left,weight)>0)
                rows.append(dict(probe=name,rule=rule,weight=weight,before=a.mean(),after=d.mean(),
                    change=stats.crossed(delta,"probes",phase,[col,lo,hi,weight,rule]),
                    exact=ref.mean(),sign_errors=np.mean(delta*ref<0),fee_only=act(empty).mean()))
    return dict(rows=rows,lock=PIN,opportunities=dict(enriched=12/13,unfiltered=np.mean(utility(base,.5)>0)))


def verify(z):
    assert len(z["rows"])==52 and z["lock"]==PIN
    for r in z["rows"]:
        stats.check_crossed(r["change"])
        assert abs(r["after"]-r["before"]-r["change"]["mean"])<1e-10
        if r["probe"]=="Unmatched identity":
            assert r["change"]["interval"]==[0.,0.]
    for weight in (0,.5):
        for rule in ("quadratic","linear"):
            rows = {r["probe"]:r["change"]["components"] for r in z["rows"]
                    if r["weight"]==weight and r["rule"]==rule}
            for group in (("FEAR","PLAY","DISGUST"),("CARE","SHAME"),("LUST","PRIDE","Reopening"),
                          ("SEEKING","Verification")):
                assert all(np.array_equal(rows[group[0]],rows[label]) for label in group[1:])
    return dict(identity=True,overlap=True,frozen=True)
