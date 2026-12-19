"""F. Fixed-policy transfer, priced preparation and equivalent progress scales."""
from itertools import product
import numpy as np
from . import world,stats
from .stats import dimensions,crossed,rng


def scales():
    t=np.linspace(0,1,201)
    x=1-t
    rows=[]
    fit=np.linspace(0,1,32)
    for name,transform,inverse in (("linear",lambda a:a,lambda a:a),
                                   ("square",lambda a:a*a,np.sqrt),
                                   ("reflected",lambda a:2*a-a*a,lambda a:1-np.sqrt(1-a))):
        y=transform(x)
        coef=np.polyfit(fit,transform(fit),2)
        assert np.max(abs(np.polyval(coef,x)-y))<1e-10
        assert np.all(np.diff(y)<0)
        rows.append(dict(scale=name,curvature=2*coef[0],inverse_error=max(abs(inverse(y)-x)),boundary=t[-1]))
    physical=[dict(acceleration=a,leverage=l,time=np.sqrt(2/(a*l))) for a,l in product((.5,2.),(.5,2.))]
    return rows,physical


def controls():
    stats.controls("F")
    out=world.controls()
    rows,_=scales()
    assert all(r["inverse_error"]<1e-10 for r in rows)
    assert abs(rows[1]["curvature"]+rows[2]["curvature"])<1e-10
    return dict(**out,opposite_curvature=True,same_physical_boundary=True)


def consequence(phase,graph,n,rep,persistence):
    t=world.make("F",phase,graph,n,rep=rep)
    x=t.initial
    start=x+t.sensor[0]
    total=np.zeros_like(x)
    for j in range(8):
        force=-.45*(x+t.sensor[j])
        x=persistence*x+force+t.innovation[j]
        total+=np.maximum(abs(x)-.25,0)**2
    return np.column_stack((np.ones(n),start,abs(start))),total


def transfer(phase):
    ns,b,w=dimensions(phase)
    output=[]
    for graph,persist,weight in (("new weights",.85,[2,1,1,.5,.5]),("new physics",.55,[1]*5)):
        x,c=consequence(phase,graph,b*w,0,persist)
        goal=c@weight
        errors=[]
        expertise=[]
        for rep in range(ns):
            old,prior=consequence("train-"+phase,"base",1200,rep,.85)
            new,observed=consequence("train-"+phase,"base",1200,rep,persist)
            model=np.linalg.lstsq(old,prior,rcond=None)[0]
            dot=x@model@weight
            q=np.linalg.qr(rng("F",phase,graph,"rotation",rep).normal(size=(5,5)))[0]
            assert np.max(abs(dot-(x@model@q)@(q.T@weight)))<1e-10
            refit=x@np.linalg.lstsq(new,observed@weight,rcond=None)[0]
            more=lambda a: np.column_stack((a,a[:,1:6]**2,a[:,1]*a[:,2]))
            nonlinear=more(x)@np.linalg.lstsq(more(new),observed@weight,rcond=None)[0]
            errors.append((np.stack((dot,refit,nonlinear))-goal)**2)
            g=rng("F",phase,graph,"independent-probe",rep)
            v=g.normal(size=100)
            expertise.append(np.mean((.85*v-(persist*v+g.normal(0,.1,100)))**2))
        s=np.stack(errors)
        output.append(dict(change=graph,mse=s.mean((0,2)),probe_mse=np.mean(expertise),
                           refit_minus_cached=crossed(s[:,1]-s[:,0],"F",phase,graph)))
    return output


def costs(phase,rep,n,slots,noise,price):
    gen=rng("F",phase,"body","draw",rep)
    target=gen.normal(size=n)
    error=gen.normal(size=n)
    old=target+noise*gen.normal(size=n)
    lost=gen.random(n)<.5
    output={}
    for sense,motor,cache in product((0,1),repeat=3):
        if sense+motor+cache>slots:
            continue
        guess=target+noise*error*(.5 if sense else 1.)
        request=(guess>=0)
        locked=(request!=(old>=0)) & lost & bool(motor)
        actual=np.where(locked,old>=0,request)
        harm=actual!=(target>=0)
        out=harm*abs(target)+.12*(1-motor)+.08*(1-cache)+price*(sense+motor+cache)
        output[f"{sense}{motor}{cache}"]=(out,locked & harm)
    return output


def measure(phase):
    ns,b,w=dimensions(phase)
    rows=[]
    for slots,missing,noise,price in product((1,2),(0,1),(.5,1.),(.01,.05,.20)):
        limit=slots-missing
        test=costs(phase,0,b*w,limit,noise,price)
        selections=[]
        for rep in range(ns):
            fit=costs("train-"+phase,rep,1000,limit,noise,price)
            selections.append(min(fit,key=lambda k:fit[k][0].mean()))
        benefit=np.stack([test["000"][0]-test[k][0] for k in selections])
        rows.append(dict(deadline=slots,shortfall=missing,noise=noise,price=price,choices=selections,
                         cells={k:dict(cost=v.mean(),locked_harm=h.mean()) for k,(v,h) in test.items()},
                         impossible=[f"{i:03b}" for i in range(8) if f"{i:03b}" not in test],
                         gain=crossed(benefit,"F",phase,str((slots,missing,noise,price)))))
    transfer_rows=transfer(phase)
    scale,phys=scales()
    report=["## When does preparation pay?", "",
            "Each row compares a subset picked on fresh practice trials with no advance preparation. "
            "Prices apply per adjustment. With no available slot the comparison must be a tie.", "",
            "| Deadline | Missing slots | Noise | Price | Cost saved |", "|---:|---:|---:|---:|---:|"]
    for row in rows:
        report.append(f"| {row['deadline']} | {row['shortfall']} | {row['noise']} | {row['price']} | {row['gain']['mean']:.5f} |")
    report+=["","## Revaluation and scale","",
             "Mean squared prediction errors are shown for the cached dot product, a refit and a nonlinear refit.", ""]
    for r in transfer_rows:
        report.append("- "+r["change"].capitalize()+" · "+" / ".join(f"{a:.5f}" for a in r["mse"]))
    report+=["","The square and reflected-square transforms have opposite curvature and preserve every "
             "ordering and boundary time. These controls do not identify an underlying human scale."]
    return dict(units={"F-body":"priced preparation","F-value":"transfer check","F-scale":"scale identity"},
                body=rows,transfer=transfer_rows,scales=scale,physics=phys,report=report,
                opportunities=dict(enriched=sum(r["deadline"]>r["shortfall"] for r in rows)/len(rows),
                                   unfiltered=rows[0]["cells"]["010"]["locked_harm"]))


def verify(z):
    assert len(z["body"])==24 and all(x["inverse_error"]<1e-10 for x in z["scales"])
    for row in z["body"]:
        stats.check_crossed(row["gain"])
        assert len(row["cells"])+len(row["impossible"])==8
        if row["deadline"]==row["shortfall"]:
            assert row["gain"]["mean"]==0.
        verify=row["cells"]["000"]["cost"]-np.mean([row["cells"][k]["cost"] for k in row["choices"]])
        assert abs(verify-row["gain"]["mean"])<1e-10
    for r in z["transfer"]:
        stats.check_crossed(r["refit_minus_cached"])
    return dict(control_reconstructed=True,same_order=True,unavailable_retained=True)
