"""This is a demonstration in a made world, not evidence about people."""
import time
from .base import CAVEAT, DOC, HOME, OUT, PACKET, encode, read, record, require, sha
from . import c,e,g,mechanics


def timing(family):
    path=HOME/("pilot-"+family)
    r=read(path/"timing.json")
    require(r["cpu"]>0 and r["seconds"]>0,"missing measured rate")
    return r


def verify():
    tests=dict(C0=c.exact,E0=e.exact,G0=g.exact,F0=mechanics.f0,H0=mechanics.h0,
               D0=mechanics.d0,B0=mechanics.b0)
    results={}
    for unit,fn in tests.items():
        a,b=fn(),fn()
        require(encode(a)==encode(b),"fixture replay "+unit)
        results[unit]=dict(answer=a,replay=True)
    a=read(OUT/"A0.json")["result"]
    require(a["pass_check"] and len(a["rates"])==5 and
            all(x["blocks"]==512 and len(x["proof"])==16 for x in a["rates"].values()),"A0")
    results["A0"]=dict(replay=True,archive=sha(OUT/"A0.json"))
    return results


def forecast():
    ct,gt=timing("C"),timing("G")
    # Extrapolate measured transitions and fits. Preserve the cold figure.
    c_units=sum(20*(q["length"]-1)/79 for q in c.grid())*3/16
    # Conservative costing of the 20 additional simple-only panels at a full pair rate.
    g_units=3*sum((1,3,10))*16*40
    return {k:dict(first_pair=t,panels=n,equivalents=units,
              projected_worker_hours=t["seconds"]*units/3600,projected_cpu_hours=t["cpu"]*units/3600)
              for k,t,n,units in (("C2",ct,2880,c_units),("G2",gt,5760,g_units))}


if __name__=="__main__":
    start,cpu=time.perf_counter(),time.process_time()
    checked=verify()
    forecasts=forecast()
    record("EXACT",dict(checks=checked,projections=forecasts,scope="Tests only"),start,cpu)
    print(list(checked), forecasts)
