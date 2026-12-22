"""This is a demonstration in a made world, not evidence about people."""
import time
from collections import defaultdict
from pathlib import Path

from runners import run_v37 as q, audit_v37 as audit, fit_v37_a as fitting
from ghostscale.validation.soundingline.v37 import a, calibrate as cal
from ghostscale.validation.soundingline.v37.base import (
    CAVEAT, HOME, OUT, PACKET, archive, authorize, read, require, save, sha, utc)


def pilots(family):
    local = HOME/("pilot-"+family)
    status = read(local/"STATUS.json")
    spec = read(local/"plan.json")
    token = q.seal(spec)
    result = read(OUT/(family+"_PILOTS.json"))
    receipts = read(local/"receipts.json")
    require(status["token"] == result["token"] == token and status["stage"]=="verified"
            and q.seal(receipts)==status["receipts"]==result["receipt_sha"]
            and len(receipts)==result["panels"]==40*len(spec["cells"]), "pilot binding")
    for i,h in enumerate(spec["pins"]):
        require(sha(local/(str(i)+".source"))==h, "pilot source")
    for i,r in enumerate(receipts):
        rep,k=divmod(i,len(spec["cells"]))
        key=q.seal([token,spec["cells"][k],spec["split"],rep])
        path=archive()/"pilot"/family/token/key
        require(key==r["identity"] and read(path/"receipt.json")==r and
                sha(path/"original.json")==sha(path/"replay.json")==r["sha"] and
                read(path/"original.json")["id"]==key, "excluded pair")
    return dict(count=len(receipts),receipts=q.seal(receipts))


def reference():
    wave="C1"
    obj=read(OUT/"C1_AUDIT.json")
    plan=read(OUT/"plans/C1.json")
    token=plan.pop("identity")
    q.check(plan,token,HOME/"capsules"/token)
    require(token==obj["registration"] and obj["panels"]==800 and len(obj["receipts"])==80,
            "C1 binding")
    observed=[]
    for i,((cell,n),table) in enumerate(zip(plan["cells"],obj["tables"],strict=True)):
        calls=[]
        for j in range(0,n,plan["chunk"]):
            chunk=archive()/wave/token/f"{i:04d}-{j:03d}"
            receipt,=chunk.glob("*/complete.json")
            folder=receipt.parent
            proof,data=q.resolve(folder,token,i,j,j+plan["chunk"])
            ident=read(folder/"identity.json")
            require(all(ident[k]==proof[k] for k in ("cell","start","stop","id")), "identity")
            decisions=[audit.independent(wave,row,cell,plan["qualification"]) for row in data]
            require(q.seal(decisions)==proof["decisions"], "C1 calls")
            calls.extend(decisions)
            observed.append(dict(key=folder.relative_to(chunk.parent).as_posix(),sha=sha(receipt)))
        require(cal.tally(calls)==table["counts"] and len(calls)==n, "C1 totals")
    require(observed==obj["receipts"], "C1 receipts")
    return dict(panels=800,chunks=80,audit=sha(OUT/"C1_AUDIT.json"))


def verify_fit(stage,spec,token,previous,choice):
    directory=fitting.LOCAL/stage
    file=OUT/("A1_"+stage.upper()+".json")
    snapshot=read(file)
    admission=read(directory/"admission.json")
    require(read(directory/"settled.json")==dict(id=token,sha=sha(file),
            admission=sha(directory/"admission.json")) and admission["id"]==snapshot["registration"]==token
            and admission["prior"]==snapshot["prior"]==previous and admission["selection"]==choice
            and snapshot["admission"]==sha(directory/"admission.json"),"stage chain")
    cells=list(a.cases(stage))
    require(admission["cases"]==list(map(list,cells)) and
            len(snapshot["proofs"])==snapshot["pairs"]==a.SCHEDULE[stage][0]*len(cells),
            "roster")
    costs=defaultdict(list)
    cpu=0.
    for j,proof in enumerate(snapshot["proofs"]):
        rep,index=divmod(j,len(cells))
        cell=cells[index]
        tag=fitting.label(cell)
        job=dict(id=token,stage=stage,cell=list(cell),rep=rep,selection=q.seal(choice))
        ident=q.seal(job)
        parent=archive()/"A1"/token/stage/(tag+"-"+str(rep).zfill(2))
        f,=parent.glob("try-*/complete.json")
        path=f.parent
        lease=read(path/"identity.json")
        receipt=read(f)
        require(path.relative_to(parent.parent).as_posix()==proof["location"] and
                lease["job"]==job and lease["identity"]==receipt["identity"]==proof["identity"]==ident
                and proof["sha"]==sha(f) and receipt["original"]==sha(path/"original.z")==sha(path/"replay.z")
                and receipt["cpu"]==proof["cpu"] and receipt["threads"]==1 and not receipt["device"],
                "fit receipt")
        raw=q.unpack(path/"original.z")
        require(raw["identity"]==ident,"fit payload")
        values=a.verify(stage,spec["namespace"],cell,rep,choice,raw["result"])
        require(values==snapshot["costs"][tag][rep] and q.seal(values)==receipt["means"],
                "reconstructed held cost")
        costs[tag].append(values)
        cpu+=receipt["cpu"]
        if j%100==99:
            print(stage,j+1,"verified",flush=True)
    outcome=(a.qualify({fitting.label(c[:2]):costs[fitting.label(c)] for c in cells})
             if stage=="pilot" else a.sweep(stage,spec["namespace"],choice,costs))
    require(abs(cpu-snapshot["cpu"])<1e-6 and q.seal(outcome)==q.seal(snapshot["outcome"]),
            "cost or outcome")
    return dict(sha=sha(file),pairs=snapshot["pairs"],cpu=cpu),outcome


def run():
    authorize()
    start=time.process_time()
    excluded={k:pilots(k) for k in "CEG"}
    prior=reference()
    print("Calibration pilots and C1 verified",flush=True)
    spec,token,keys=fitting.binding()
    record={}
    previous=choice=None
    for stage in fitting.STAGES:
        proof,score=verify_fit(stage,spec,token,previous,choice)
        record[stage]=proof
        previous=proof["sha"]
        if stage=="pilot":
            choice=score["choice"]
    result=dict(caveat=CAVEAT,packet=PACKET,pilots=excluded,C1=prior,A1=record,
                completed=utc(),audit_cpu=time.process_time()-start)
    dest=OUT/"CHECKED_ARCHIVES.json"
    require(not dest.exists(),"existing audit")
    save(dest,result)
    print(result,flush=True)


if __name__=="__main__":
    with q.exclusive(HOME/"archive-audit.lock"):
        run()
