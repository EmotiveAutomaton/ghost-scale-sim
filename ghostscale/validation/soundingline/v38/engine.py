"""This is a demonstration in a made world, not evidence about people."""
import json
import time
import os
import zlib
import numpy as np
from . import design as d, runtime as rt, stats, scoring as sc
from . import person_models as p, collective_room as m, rage_and_titlepage as r, schemas as s
from . import matrix_check as alt
from .design import read,seal,encode,sha,require,HOME,OUT

MODELS={"P":p,"M":m,"R":r,"S":s}
BATCH=10


def ranges(layout,stage,count):
    first=int(stage=="pilot" and layout["index"]==0)
    if first:
        yield 0,1
    for i in range(0,count,BATCH):
        yield max(i,first),min(count,i+BATCH)


def prefix(layout,stage):
    return f'{layout["unit"]}/a{layout["attempt"]}/{stage}/{layout["index"]:04d}'


def where(root,layout,stage,start):
    return root/prefix(layout,stage)/str(start)


def make(layout,stage,j,cutoff,second=False):
    unit=layout["unit"]
    opts={"repair":bool(layout["attempt"])}
    if unit=="S2":
        opts["cutoff"]=cutoff
    if second:
        require(unit in ("P1","M1"),"independent solver scope")
        opts["solver"]=alt.refit if unit=="P1" else alt.allocation
    return MODELS[unit[0]].panel(layout["cell"],*stats.draws(layout,stage,j),**opts)


def batches(path):
    return sorted(path.glob("try-*/complete.json"))


def recover(path,key):
    complete=batches(path)
    require(len(complete)==1,"missing or duplicate completion")
    receipt=read(complete[0])
    require(receipt["key"]==key,"batch identity")
    data=[]
    for name in ("original","replay"):
        body=(complete[0].parent/(name+".z")).read_bytes()
        require(d.digest(body)==receipt["digest"],"unverified "+name)
        data.append(body)
    require(data[0]==data[1],"unequal replay")
    obj=json.loads(zlib.decompress(data[0]))
    require(obj["key"]==key and len(obj["rows"])==key["end"]-key["start"],"batch extent")
    return receipt,obj["rows"]


def verify_rows(layout,stage,start,rows):
    for j,row in enumerate(rows,start):
        sc.verify(layout["unit"],layout["cell"],row,stats.draws(layout,stage,j)[1])


def batch(root,token,layout,stage,start,end,cutoff,pulse):
    path=where(root,layout,stage,start)
    key=dict(plan=token,layout=seal(layout),stage=stage,start=start,end=end,cutoff=cutoff)
    completed=bool(batches(path))
    if not completed:
        rt.resources()
        dest=path/f"try-{len(list(path.glob('try-*'))):03d}"
        dest.mkdir(parents=True)
        before=time.perf_counter()
        begin=time.process_time()
        hashes=[]
        for name in ("original","replay"):
            values=[]
            for j in range(start,end):
                pulse(layout,stage,j,name)
                values.append(make(layout,stage,j,cutoff))
            body=zlib.compress(encode(dict(key=key,rows=values)),level=2)
            rt.atomic(dest/(name+".z"),body)
            hashes.append(d.digest(body))
            del values
        require(hashes[0]==hashes[1],"deterministic replay")
        rows=json.loads(zlib.decompress((dest/"original.z").read_bytes()))["rows"]
        verify_rows(layout,stage,start,rows)
        prov=dict(key=key,digest=hashes[0],utc=rt.utc(),cpu=time.process_time()-begin,
                  elapsed=time.perf_counter()-before,worker=os.getpid())
        rt.once(dest/"complete.json",prov)
    proof,rows=recover(path,key)
    if completed:
        verify_rows(layout,stage,start,rows)
    return proof,rows


def timed(token,layout,grid,pulse):
    stamp=OUT/layout["unit"]/str(layout["attempt"])/"FORECAST.json"
    proof,_=batch(rt.archive()/token,token,layout,"pilot",0,1,None,pulse)
    projected={s:grid["cells"]*grid[s]*proof["elapsed"] for s in ("pilot","primary")}
    item=dict(first=proof,seconds_with_replay=projected,layout=layout,informational=True)
    rt.once(stamp,item)
    print(layout["unit"],"seconds with replay",projected,flush=True)
    return item


def cell_path(layout,stage):
    return HOME/"cells"/(prefix(layout,stage)+".json")


def summarize(layout,stage,rows):
    unit=layout["unit"]
    seed=d.address(unit,stage,layout,"aggregate",0)
    return sc.reduce_cell(unit,layout["cell"],rows,np.random.default_rng([38,seed]),stage)


def collect(token,layout,stage,n,cutoff,pulse):
    rows=[]
    proofs=[]
    for start,end in ranges(layout,stage,n):
        proof,records=batch(rt.archive()/token,token,layout,stage,start,end,cutoff,pulse)
        for row in records:
            row=sc.compact(row)
            if "paired" in row:
                row["paired"]=np.asarray(row["paired"])
            rows.append(row)
        proofs.append(proof)
    require(len(rows)==n,"incomplete roster")
    summary=summarize(layout,stage,rows)
    record=dict(plan=token,layout=seal(layout),stage=stage,evidence=proofs,summary=summary)
    rt.once(cell_path(layout,stage),record)


def audit(token,layout,stage,n,cutoff):
    # Re-open both archives. No gate or interval is taken from a worker's decision flag.
    record=read(cell_path(layout,stage))
    require((record["plan"],record["layout"],record["stage"])==(token,seal(layout),stage),"cell")
    root=rt.archive()/token
    compact=[]
    for (start,end),proof in zip(ranges(layout,stage,n),record["evidence"],strict=True):
        key=dict(plan=token,layout=seal(layout),stage=stage,start=start,end=end,cutoff=cutoff)
        current,rows=recover(where(root,layout,stage,start),key)
        require(proof==current,"cell proof")
        verify_rows(layout,stage,start,rows)
        for row in rows:
            item=sc.compact(row)
            if "paired" in row:
                item["paired"]=np.array(item["paired"])
            compact.append(item)
    result=summarize(layout,stage,compact)
    require(seal(result)==seal(record["summary"]) and len(compact)==n,"cell audit")
    return record


def layout_list(grid,a):
    chosen=grid["layouts"][a::2]
    require(len(chosen)==grid["cells"] and all(x["attempt"]==a and x["index"]==i
            for i,x in enumerate(chosen)),"attempt layout")
    return chosen


def parity(token,layout,proof):
    audit_row=read(cell_path(layout,"primary"))
    require(seal(audit_row)==proof,"matrix source")
    diffs=[]
    for start,end in ranges(layout,"primary",40):
        key=dict(plan=token,layout=seal(layout),stage="primary",start=start,end=end,cutoff=None)
        record,rows=recover(where(rt.archive()/token,layout,"primary",start),key)
        require(record==audit_row["evidence"][start//BATCH],"matrix batch")
        for j,row in enumerate(rows,start):
            other=make(layout,"primary",j,None,True)
            replay=make(layout,"primary",j,None,True)
            require(seal(other)==seal(replay),"matrix replay")
            diffs.append(alt.discrepancy(row,other))
    require(len(diffs)==40,"matrix count")
    return dict(cell=layout["cell"],n=40,discrepancies=diffs,maximum=max(diffs),
                passed=max(diffs)<=1e-6,source=proof)


def file_for(unit,a,stage):
    return OUT/unit/str(a)/(stage+".json")


def scientific_gate(unit,summaries,controls):
    result=sc.qualify(unit,summaries)
    if unit=="R1":
        require(len(controls["corners"])==32 and controls["legacy"]==7776,"corner census")
        for c in controls["corners"]:
            for test in c["checks"]:
                if not test["passed"]:
                    result["failures"].append(dict(reason="parity",cell=c["cell"],arm=test["name"]))
        result["passed"]=not result["failures"]
    return result


def reference(unit,a):
    def calculate():
        if unit=="R1":
            return dict(legacy=r.legacy(),corners=r.corners(bool(a)))
        return {}
    first=calculate()
    require(seal(first)==seal(calculate()),"control replay")
    return first


def special_path(layout):
    return HOME/"matrix"/layout["unit"]/(str(layout["index"])+".json")


def grid_for(unit):
    return read(rt.LAYOUT)["grids"][unit]


def run_shard(job,slot,pulse):
    token,unit,a,stage=(job[k] for k in ("token","unit","attempt","stage"))
    grid=grid_for(unit)
    layouts=layout_list(grid,a)
    rt.resources()
    for layout in layouts[slot::2]:
        rt.resources()
        i=layout["index"]
        pulse(layout,stage,0,"begin",True)
        if stage=="matrix":
            proof=read(file_for(unit,a,"primary"))["proofs"][i]
            result=parity(token,layout,proof)
            rt.once(special_path(layout),result)
        elif stage=="audit":
            record=audit(token,layout,job["split"],grid[job["split"]],job["cutoff"])
            rt.once(cell_path(layout,job["split"]).with_suffix(".audit.json"),
                    dict(proof=seal(record),n=record["summary"]["n"]))
        else:
            collect(token,layout,stage,grid[stage],job["cutoff"],pulse)
        pulse(layout,stage,0,"checked",True)


def stage_summary(token,unit,a,stage,cutoff,controls,receipts,prior):
    grid=grid_for(unit)
    results=[]
    proofs=[]
    active=cpu=0.
    for layout in layout_list(grid,a):
        path=cell_path(layout,stage)
        item=read(path)
        proof=seal(item)
        require(read(path.with_suffix(".audit.json"))==dict(proof=proof,n=grid[stage]) and
                item["plan"]==token and item["layout"]==seal(layout) and
                item["summary"]["cell"]==layout["cell"] and item["summary"]["n"]==grid[stage],
                "audit mismatch")
        results.append(item["summary"])
        for e in item["evidence"]:
            active+=e["elapsed"]
            cpu+=e["cpu"]
        proofs.append(proof)
    if stage=="primary":
        gate=scientific_gate(unit,results,controls)
    else:
        gate={"passed":True,"failures":[],"checks":["excluded pilots"]}
    obj=dict(unit=unit,attempt=a,stage=stage,plan=token,prior=prior,cutoff=cutoff,
             cells=results,gate=gate,controls=controls,proofs=proofs,workers=receipts,
             seconds=active,cpu=cpu,verified=True)
    rt.once(file_for(unit,a,stage),obj)
    return read(file_for(unit,a,stage))
