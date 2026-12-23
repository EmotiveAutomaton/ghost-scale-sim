"""This is a demonstration in a made world, not evidence about people."""
from itertools import product
from pathlib import Path
import json
import hashlib
import zlib

CAVEAT = "This is a demonstration in a made world, not evidence about people."
PACKET = "f0adafd189623ee825dd5b12b28c7b854a2f3e1c74c23c0fa22863d428aae83f"
ROOT = Path(__file__).resolve().parents[4]
DOC = ROOT / "docs/versions/v38-collective-room-and-arrows/"
OUT = ROOT / "results/v38"
HOME = ROOT.parent / ".local/v38"
OLD = ROOT.parent / ".local/v37"
LEAF = ROOT / "docs/exchange/NS1/G/dec22a"
EXACT = ("P0", "M0", "R0", "S0")
CORE = ("P1","M1","R1","S1","P2","P3","M2","M3","R2","R3","S2")
RESERVE = ("P-reserve-100","M-reserve-N8","R-reserve-stress-decay","S-reserve-from-scratch")
ORDER = CORE + RESERVE
BOOT = 2000
TRANSFERS = ("graph","roles")
SOURCES = ("none","selection","weights","arrows","proxy")
DOSES = (.15,.30,.50)
COSTS = (0.,.75,1.5,3.)
WIDTHS = (1,2,3,4,6)
COUNTS = (1,2,3,4,6,8,12)
HIGHLIGHTS = ("full","top2","top4","top8","widen")
SPECIAL = RESERVE[-1]


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def encode(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,
                      separators=(",",":"),default=lambda a:a.tolist()).encode()


def digest(b):
    return hashlib.sha256(b).hexdigest()


def seal(x):
    return digest(encode(x))


def sha(p):
    return digest(Path(p).read_bytes())


def read(p):
    return json.loads(Path(p).read_bytes())


def cells(unit):
    require(unit in ORDER,"unit")
    if unit==SPECIAL:
        for target in ("P1","M1"):
            yield dict(target=target)
    elif unit[0]=="P":
        schedule=unit in ("P2",RESERVE[0])
        for r,n,logged,world in product((.70,.85),(7,21,60,160) if schedule else (26,),
                                         (True,False) if schedule else (True,),SOURCES):
            for dose in ((0.,) if world in ("none","selection") else DOSES):
                yield dict(world=world,r=r,steps=n,logged=logged,dose=dose,correlated=unit=="P3")
    elif unit[0]=="M":
        if unit in ("M1",RESERVE[1]):
            sizes=(2,3,4,5) if unit=="M1" else (6,8,12)
            for n,c in product(sizes,COSTS):
                yield dict(world="room",n=n,c=c)
                yield dict(world="identical",n=n,c=c)
        if unit in ("M2",RESERVE[1]):
            for n in ((4,) if unit=="M2" else (6,8,12)):
                for k,memory,c in product(range(n+1),(0,5),COSTS):
                    yield dict(world="mixed",n=n,c=c,honest=k,memory=memory)
        if unit=="M3":
            for n,c,noise in product((2,3,4,5),COSTS,(.25,.5,1.)):
                yield dict(world="observer",n=n,c=c,noise=noise)
    elif unit[0]=="R":
        for half in ((1,4,12) if unit==RESERVE[2] else (4,)):
            common=dict(half=half,renew=unit==RESERVE[2])
            if unit in ("R1",RESERVE[2]):
                for world,q,pi in (("slip",.05,.98),("vent",.5,.5)):
                    yield dict(common,world=world,q=q,pi=pi,alpha=1.,moral=.2,fee=.25)
                for q,pi,alpha,moral,fee in product((.2,.5,.8),(.1,.25,.5,.75,.9),
                        (.5,.6,.7,.8,.85,.9,1.),(.2,.5),(.1,.25,.4)):
                    yield dict(common,world="conflict",q=q,pi=pi,alpha=alpha,moral=moral,fee=fee)
            if unit in ("R2",RESERVE[2]):
                for q in range(101):
                    yield dict(common,world="crossover",q=q/100,pi=.5,alpha=.7,moral=.2,fee=.25)
            if unit=="R3":
                for q,pi,alpha in product((.2,.5,.8),(.1,.25,.5,.75,.9),(.5,.7,.85,1.)):
                    yield dict(common,world="menu",q=q,pi=pi,alpha=alpha,moral=.2,fee=.25)
    elif unit=="S1":
        for k in COUNTS:
            yield dict(k=k)
    else:
        for change in (False,True):
            yield dict(reversal=change)


def address(unit,stage,layout,stream,rep):
    return zlib.crc32(encode(["V38",unit[0],stage,layout,stream,rep]))


def build():
    used=set()
    grids={}
    for unit in ORDER:
        if unit==SPECIAL:
            continue
        count=100 if unit==RESERVE[0] else 200
        rows=[]
        for i,c in enumerate(cells(unit)):
            for attempt in (0,1):
                ns=0
                while True:
                    layout=dict(unit=unit,attempt=attempt,index=i,cell=c,salt=ns)
                    keys=set()
                    for stage,n in (("pilot",40),("primary",count)):
                        keys.add(address(unit,stage,layout,"aggregate",0))
                        for name in ("world","bootstrap"):
                            prefix=zlib.crc32(encode(["V38",unit[0],stage,layout,name,0])[:-2])
                            keys.update(zlib.crc32(str(r).encode()+b"]",prefix) for r in range(n))
                    if len(keys)==2*(41+count) and used.isdisjoint(keys):
                        break
                    ns+=1
                    require(ns<10000,"address exhaustion")
                used.update(keys)
                rows.append(layout)
        grids[unit]=dict(layouts=rows,primary=count,pilot=40,cells=len(rows)//2)
    return dict(grids=grids,streams=len(used),keys=seal(sorted(used)))
