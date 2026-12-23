"""This is a demonstration in a made world, not evidence about people."""
from itertools import product
import zlib
import numpy as np

from . import a, a_follow as af, b, c, d, e, e_repair, f, g, g_repair, h, calibrate as cal
from .base import HOME, OUT, TRANSFERS, digest, encode, read, require, stream

CORE = ("A2","A3","F","H","D","D3","B","B2")
RESERVE = ("A4","Cfast","Cslow","Frenew","H48","Emix","Gtwo","C100","G100")
UNITS = ("Erepair", *CORE, *RESERVE)
CROSSED = ("A2","A3","A4","D","B")
SPEED = dict(Cfast=.5,Cslow=.05,C100=.25)


def stages(unit):
    if unit=="D":
        return ("cut","pilot","screen","primary")
    if unit in CROSSED:
        return ("pilot","screen","primary")
    if unit in ("Cfast","Cslow"):
        return ("moments","pilot","primary")
    return ("pilot","primary")


def roster(unit,stage):
    pilot = stage=="pilot"
    require(unit in UNITS and stage in stages(unit), "study")
    if unit in CROSSED:
        lives = {"A2":[65],"A3":af.LENGTHS,"A4":[128]}.get(unit,[60])
        repeats = 40 if stage in ("cut","pilot") else a.SCHEDULE[stage][0]
        return [(dict(transfer=t,life=life),repeats) for t,life in product(TRANSFERS,lives)]
    if unit.startswith("E"):
        if pilot:
            cells = list(read(HOME/"pilot-E/plan.json")["cells"])
            cells.append(dict(world="direct",writers=3000,incidents=5000,median=1,
                              mirror=.3,half=6,size=.5))
        else:
            cells = [x for x,n in cal.roster("E",{},{})]
            if unit=="Emix":
                cells = [x for x in cells if x["world"] in ("state","style","variable","none")]
        return [(dict(x,mixture=unit=="Emix",repair=1),40 if pilot else 200) for x in cells]
    if unit.startswith("F"):
        cells = list(f.cells())
        return [(x,1) for x in ([cells[0],cells[-1]] if pilot else cells)]
    if unit.startswith("H"):
        cells = list(h.cells(24 if unit=="H" else 48))
        return [(x,40 if pilot else 200) for x in cells]
    if unit=="D3":
        return [(dict(transfer=t,users=n,count=k),40 if pilot else 200)
                for t,n,k in product(TRANSFERS,(80,200,800),(1,2,4,8,16))]
    if unit=="B2":
        return [(dict(transfer=t,world=w,noise=z),40 if pilot else 200)
                for t,w,z in product(TRANSFERS,b.WORLDS,b.NOISE)]
    if unit in SPEED:
        speed = SPEED[unit]
        if stage=="moments":
            return [(dict(c.REF,noise=0.,world="own",speed=speed),40)]
        if pilot:
            return [(dict(c.REF,world=w,speed=speed),40) for w in c.WORLDS]
        return [(x,100 if unit=="C100" else 20) for x in c.grid(speed)]
    if pilot:
        return [(dict(x,two=unit=="Gtwo"),40) for x in g.pilots()]
    return [(dict(x,two=unit=="Gtwo"),100 if unit=="G100" else n)
            for x,n in cal.roster("G2",{},{})]


def split(unit,stage):
    if unit in SPEED or unit.startswith(("G","E")):
        return (unit+stage).lower()+"-locked"
    return ("renew" if unit=="Frenew" else unit.lower())+"-"+stage


def cfg(unit,stage,cell,rep):
    if unit=="Gtwo" and stage=="primary" and rep>=20:
        return dict(cell,simple_only=True)
    return cell


def addresses(unit,stage,cell,rep):
    s = split(unit,stage)
    t,ns = cell.get("transfer"),cell["namespace"]
    if unit in CROSSED:
        nb = 1 if stage=="cut" else a.SCHEDULE[stage][1]
        if unit.startswith("A"):
            yield "A",s,cell,"population",rep
            for j in range(nb):
                for k in ("public","plant"):
                    yield "A",s,cell,k,j
        elif unit=="B":
            layout = dict(namespace=ns)
            for w in b.WORLDS:
                yield "B",s,[layout,w],"fit",rep
            for j in range(nb):
                for k in ("held-scenes","held-actions"):
                    yield "B",s,[layout,t],k,j
        elif stage in ("cut","pilot"):
            yield "D",s,cell,"development",rep
        else:
            yield "D",s,cell,"agents",rep
            for j in range(nb):
                yield "D",s,cell,"trajectories",j
        return
    if unit=="B2":
        for k in ("fit","episodes","actions"):
            yield "B",s,[dict(namespace=ns),t,cell["world"],cell["noise"]],k,rep
        return
    if unit in SPEED:
        keys = ("observations",) if stage=="moments" else ("observations","whole-sequence")
    elif unit.startswith("E"):
        keys = ("incidents","writers")
    elif unit.startswith("G"):
        keys = ("diary","resample")
    elif unit.startswith("H"):
        keys = ("matches","whole-users") if cell["world"]=="labels" else ("matches",)
    elif unit.startswith("F"):
        keys = ("lives","whole-lives","renewal") if unit=="Frenew" else ("lives","whole-lives")
    else:
        keys = ("lives","whole-agents")
    for k in keys:
        yield unit[0],s,cfg(unit,stage,cell,rep),k,rep


def extras(unit,stage,cell):
    if unit.startswith("H") and stage=="primary" and 0<cell["share"]<1:
        yield "H",split(unit,stage),cell,"whole-panels",0
    if unit in CROSSED and stage in ("screen","primary"):
        yield unit[0],split(unit,stage),dict(namespace=cell["namespace"]),"crossed",0


def index(rows):
    items = {}
    for a0 in rows:
        raw = encode(["V37",*a0])
        k = zlib.crc32(raw)
        if k in items and items[k]!=raw:
            return None
        items[k] = raw
    return items


def allocate(unit,used):
    """Resolve entire crossed grids together. Other cells have independent namespaces."""
    stages_out, hashes = {}, {}
    for stage in stages(unit):
        original = roster(unit,stage)
        groups = [original] if unit in CROSSED else [[item] for item in original]
        result = []
        for group in groups:
            ns = 0
            while True:
                candidate = [(dict(c0,namespace=ns),n) for c0,n in group]
                def candidates():
                    for c0,n in candidate:
                        for r in range(n):
                            yield from addresses(unit,stage,c0,r)
                        yield from extras(unit,stage,c0)
                batch = index(candidates())
                if batch and used.isdisjoint(batch):
                    break
                ns += 1
            used.update(batch)
            hashes.update({str(k):digest(raw) for k,raw in batch.items()})
            result.extend(candidate)
        stages_out[stage] = result
    return stages_out, hashes


def run(unit,stage,cell,rep,locks):
    s = split(unit,stage)
    t,ns = cell.get("transfer"),cell["namespace"]
    if unit in CROSSED:
        if stage=="cut":
            return d.stable_thresholds(d.scene(stream("D",s,cell,"development",rep),t,40))
        _,nb,n,*_ = a.SCHEDULE[stage]
        if unit.startswith("A"):
            return [af.run_block(unit,stage,t,rep,j,ns,cell["life"]) for j in range(nb)]
        if unit=="B":
            return [b.b1(s,dict(namespace=ns),rep,t,j,n) for j in range(nb)]
        cut = locks["cut"][t]
        if stage=="pilot":
            tape=d.scene(stream("D",s,cell,"development",rep),t,n)
            return {w:d.development(tape,w,cut) for w in d.WORLDS}
        actor=d.scene(stream("D",s,cell,"agents",rep),t,n)
        out=[]
        for j in range(nb):
            tape=d.scene(stream("D",s,cell,"trajectories",j),t,n)
            for k in ("sign","onset","coins"):
                tape[k]=actor[k]
            out.append({w:d.evaluate(tape,w,cut,locks["pilot"][t][w]) for w in d.WORLDS})
        return out
    if unit=="D3":
        return d.d3(cell,s,rep,locks["D"]["cut"][t],locks["D"]["pilot"][t]["attended"])
    if unit=="B2":
        return b.b2(s,dict(namespace=ns),t,cell["world"],cell["noise"],rep)
    if unit in SPEED:
        if stage=="moments":
            x=c.modes(stream("C",s,cell,"observations",rep),cell)
            flat=x.reshape(-1,4)
            return dict(n=len(flat),sx=flat.sum(0),ss=flat.T@flat,
                        lag=x[:,:-1].reshape(-1,4).T@x[:,1:].reshape(-1,4))
        cell=dict(cell,moments=locks["moments"],choice=locks["C"]["choice"])
        return c.panel(cell,s,rep)
    fn = {"G":g_repair.panel,"E":e_repair.panel,"F":f.panel,"H":h.panel}[unit[0]]
    return fn(cfg(unit,stage,cell,rep),s,rep)
