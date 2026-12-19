"""Crossed resampling keeps repeated layouts and fits paired."""
import numpy as np
from .protocol import rng, TRANSFERS, PANELS


def summarize(payloads):
    first = payloads[0]
    m, b, n = PANELS[first["stage"]]
    if len(payloads) != m or sorted(p["rep"] for p in payloads) != list(range(m)):
        raise ValueError("incomplete independent fits")
    data = np.array([[[r["means"]["candidate"], r["means"]["rival"]]
                      for r in p["rows"]] for p in sorted(payloads,key=lambda p:p["rep"])])
    data = data.reshape(m,2,b,2)
    diff = data[:,:,:,1] - data[:,:,:,0]
    gen = rng(first["family"],first["stage"],"both","bootstrap",0)
    fit = gen.multinomial(m, np.ones(m)/m, 2000)/m
    world = gen.multinomial(b, np.ones(b)/b, 2000)/b
    both = np.einsum("di,itj,dj->dt",fit,diff,world)
    axis1 = fit @ diff.mean(2)
    axis2 = world @ diff.mean(0).T
    avg = diff.mean((0,2))
    radius = np.quantile(abs(both-avg).max(1),.95)
    result = {}
    for i, name in enumerate(TRANSFERS):
        q = lambda samples: np.quantile(samples[:,i],[.025,.975]).tolist()
        c, r = data[:,i].mean((0,1))
        result[name] = dict(candidate=c,rival=r,gain=avg[i],ci95=q(both),fit95=q(axis1),
                            world95=q(axis2),simultaneous95=[avg[i]-radius,avg[i]+radius],
                            fits=m,blocks=b,worlds=b*n,paired=m*b*n)
    return result
