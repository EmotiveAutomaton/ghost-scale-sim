"""Finite contrasts. Listing a cell does not grant it runtime credit."""
from itertools import product
from .protocol import digest, encode

GRIDS = {
    "R1": dict(layout=range(12),horizon=[4,8,16],noise=[.25,.5,1.],price=[.01,.05,.10,.20]),
    "R2": dict(acquisition=[20,80,200,400],saving=[0,.055,.11],omit=[0,.01,.05,.20],
               delay=[0,4,16],shock=["surprise","pressure","noise"]),
    "R3": dict(pins=[0,1,2],reliability=[.5,.65,.9],refusal=["none","random","conflict"],
               event=["return","durable","transient","stable"],hold=[1,4,12]),
    "R4": dict(weight=[0,.1,.5,1],source=["evasion","pursuit","obstacles"],
               target=["normal","mapping","dynamics"],audience=[.5,.65,.9],size=["small","expanded"]),
    "R5": dict(decay=["equal","unequal"],history=[1,4,16],noise=[.1,.5,1.],
               release=["none","uncertain","free"],pressure=[0,.25,.5,1]),
    "R6": dict(dim=[3,5,9],motor=[4,8,16],rotation=[0,1],affordance=["intact","remove","restore"])
}


def bank():
    out = {}
    for key, axes in GRIDS.items():
        for ix, levels in enumerate(product(*axes.values())):
            config = dict(zip(axes,levels))
            if key == "R1":
                h, n, p = levels[1:]
                if h != 8 and p != .05:
                    continue
            out[f"{key}-{ix:04d}"] = config
    return out


def grid_hash():
    return digest(encode(bank()))
