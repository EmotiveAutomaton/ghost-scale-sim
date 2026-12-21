"""This is a demonstration in a made world, not evidence about people."""
from itertools import product
import numpy as np
from .base import TRANSFERS, encode, require, stream


def roster(wave, qualification, pilot_plan):
    if wave=="E":
        from .e import cells
        # Start with the reference before extending the grid.
        grid=sorted(cells(),key=lambda c:(c["incidents"]!=20000,c["writers"]!=1000,
                  c["median"]!=6,c["mirror"]!=.3,c["half"]!=6,c["size"]!=.5))
        return [(cell,200) for cell in grid]
    if wave in ("G1","G2"):
        from .g import cells
        if wave=="G1":
            return [(cell,200) for cell in cells()]
        return [(cell,40) for days,r in product((1,3,10),(.5,.7,.9)) for cell in cells(days,r)]
    if wave in ("C1","C2"):
        from .c import grid,pilots
        cells=pilot_plan["cells"] if wave=="C1" else grid()
        return [(dict(c,moments=pilot_plan["cells"][0]["moments"],
                      choice=qualification["choice"]),200 if wave=="C1" else 20) for c in cells]
    raise ValueError("unknown wave")


def configuration(wave,cell,rep):
    if wave=="G2" and rep>=20:
        return dict(cell,simple_only=True)
    return cell


def addresses(wave,cell,rep):
    if wave.startswith("C"):
        cell={k:v for k,v in cell.items() if k not in ("choice","moments")}
    for name in {"C":("observations","whole-sequence"),"E":("incidents","writers"),
                 "G":("diary","resample")}[wave[0]]:
        yield [wave[0],wave.lower()+"-locked",cell,name,rep]


def summarize(wave,cell,q,qual,rep):
    """Reconstruct decisions from the retained numerical evidence."""
    if wave=="E":
        v=q["values"]
        require(sum(q["bands"])==cell["incidents"] and all(0<=n<=m for n,m in
                zip(q["direct_bands"],q["bands"])),"E exposure")
        calls={k:None if v[k] is None else v[k][2]<0 and v[k][0]<0
               for k in ("shift","omitted","band","common","direct","direct_common")}
        calls["style"]=None if v["shift"] is None or v["band"] is None else (
            calls["shift"] and max(-v["band"][1],v["band"][2])<abs(v["shift"][0])/2)
        require(q["calls"]==calls,"E ruling")
        for name in ("band","common","direct","direct_common"):
            if v[name] is not None:
                require(abs(v[name][0]-v[name+"_early"][0]+v[name+"_late"][0])<1e-10,"E band contrast")
        return calls
    if wave.startswith("G"):
        calls={}
        require(q["reports"]%3==0 and all(0<f<1 for f in q["floor"]),"G diary")
        for method in ["simple"]+([] if cell.get("simple_only") else ["ceiling"]):
            a=q[method]
            lo,hi=np.asarray(a["limits"])
            require(np.isfinite([lo,hi]).all() and (lo<=hi).all(),"G interval")
            if method=="ceiling":
                beta=np.array([y["beta"][j] for y in a["fits"] for j in (6,7)])
                se=np.array([y["se"][j] for y in a["fits"] for j in (6,7)])
                beta=np.r_[beta,beta[0]-beta[2]]
                se=np.r_[se,np.hypot(se[0],se[2])]
                require(np.max(abs(beta-1.96*se-lo))<1e-10 and
                        np.max(abs(beta+1.96*se-hi))<1e-10,"G likelihood limits")
            for i,k in ((0,"current"),(1,"lagged"),(4,"specific")):
                calls[method+"_"+k]=bool(lo[i]>0 if i==4 else lo[i]>0 or hi[i]<0)
        return calls
    fixed,switch=[np.array(q["scores"][m+str(k)]) for m,k in qual["choice"]]
    g=np.stack([switch-q["scores"]["smooth"],switch-fixed],1)
    layout={k:v for k,v in cell.items() if k not in ("choice","moments")}
    idx=stream("C",wave.lower()+"-locked",layout,"whole-sequence",rep).integers(100,size=(2000,100))
    ci=np.quantile(g[idx].mean(1),[.025,.975],axis=0)
    found=bool(np.min(g.mean(0))>.005 and np.min(ci[0])>0)
    require(np.allclose(ci,q["limits"],atol=1e-10,rtol=0) and found==q["called"],"C ruling")
    signal=q["features"][2]
    return dict(modes=found,crowd=None if not found or signal is None else
                (signal-qual["threshold"])*qual["sign"]>0)


def tally(rows):
    return {k:dict(positive=sum(int(bool(r[k])) for r in rows),
                   available=sum(r[k] is not None for r in rows)) for k in rows[0]}


def gates(wave,tables):
    """C2 and G2 are descriptive maps. All bars use their stated denominator."""
    errors=[]
    for i,item in enumerate(tables):
        cell=item["cell"]
        w=cell["world"]
        gated=[]
        if wave=="G1" and w in ("none","node","exposure","carry"):
            gated=["ceiling_current","ceiling_lagged"]
        if wave=="G1" and w=="general":
            gated=["ceiling_specific"]
        if wave=="C1" and w in ("smooth","none"):
            gated=["modes"]
        if wave=="E":
            if w in ("none","terse","variable"):
                gated.append("shift")
            if w in ("style","variable"):
                gated.append("band")
            if w=="direct":
                gated.append("direct")
        for name in gated:
            a=item["counts"][name]
            if a["available"]!=200 or a["positive"]>20:
                errors.append(dict(index=i,world=w,endpoint=name,**a))
    trends={}
    if wave in ("E","G1"):
        commands=[("state","shift"),("state","band"),("style","shift")] if wave=="E" else [
                  ("arrow","ceiling_current"),("lagged","ceiling_lagged"),("general","ceiling_current")]
        for w,key in commands:
            group=[t for t in tables if t["cell"]["world"]==w]
            rates=[]
            for size in sorted({t["cell"]["size"] for t in group}):
                parts=[t["counts"][key] for t in group if t["cell"]["size"]==size]
                n=sum(x["available"] for x in parts)
                rates.append(sum(x["positive"] for x in parts)/n if n else -1)
            trends[w+"_"+key]=rates
            if len(rates)<2 or rates[-1]<=rates[0] or any(b<a for a,b in zip(rates,rates[1:])):
                errors.append(dict(world=w,endpoint=key,reason="recovery by size",rates=rates))
    return dict(passed=not errors,failures=errors,recovery=trends)
