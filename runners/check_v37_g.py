"""This is a demonstration in a made world, not evidence about people."""
import time
from runners import run_v37 as q, audit_v37 as audit, repair_v37_g as repair
from ghostscale.validation.soundingline.v37 import calibrate as cal
from ghostscale.validation.soundingline.v37.base import (
    CAVEAT, HOME, OUT, PACKET, archive, authorize, read, require, save, sha, utc)


def check():
    authorize()
    spec, token = repair.binding()
    status = q.status(repair.LOCAL)
    require(status["id"] == token and status["state"] == "verified" and
            status["wave"] == "G2" and status["audit"] == sha(OUT/"G2_REPAIR.json"), "terminal")
    prior = repair.CONTROL
    stages = {}
    for w in repair.STAGES:
        start = time.process_time()
        root = archive()/"G-repair"/token/w
        result = read(OUT/(w+"_REPAIR.json"))
        require(result["registration"] == token and result["prior"] == prior and
                result["packet"] == PACKET and result["wave"] == w, "registration chain")
        proofs, tables, pilot = [], [], {}
        charged = 0.
        for i,(cell,n) in enumerate(spec["stages"][w]):
            rows, calls = [], []
            for a,b in repair.batches(w, i, n):
                path, = (root/f"{i:04d}-{a:03d}").glob("*/complete.json")
                receipt, group = q.resolve(path.parent,token,i,a,b)
                lease = read(path.parent/"identity.json")
                require(lease["prior"] == prior and lease["wave"] == w and all(
                    lease[k] == receipt[k] for k in ("cell","id","start","stop")), "lease")
                charged += receipt["cpu"]
                proofs.append(dict(key=path.parent.relative_to(root).as_posix(),sha=sha(path)))
                decisions = []
                for row in group:
                    cfg = cal.configuration(w,cell,row["rep"])
                    v = row["result"]
                    require(("ceiling" in v) == (w!="G2" or row["rep"]<20), "pair")
                    d = audit.independent(w,row,cfg,{})
                    require(d == cal.summarize(w,cfg,v,{},row["rep"]), "decision")
                    decisions.append(d)
                    rows.append(v)
                require(q.seal(decisions) == receipt["decisions"], "decision binding")
                calls.extend(decisions)
            require(len(rows) == n, "denominator")
            counts = {k:dict(positive=sum(1 for d in calls if d.get(k)),
                             available=sum(k in d for d in calls)) for k in calls[0]}
            tab = dict(cell=cell, n=n, counts=counts, detail=audit.summarize(w,rows))
            require(q.seal(tab) == q.seal(read(repair.LOCAL/w/f"{i:04d}.json")), "cell")
            tables.append(tab)
            if w=="Gpilot":
                pilot[cell["world"]] = rows
        gates = repair.qualification(pilot) if w=="Gpilot" else cal.gates(w,tables)
        require(gates["passed"] and gates == result["gates"] and
                q.seal(tables) == q.seal(result["tables"]) and result["receipts"] == proofs and
                abs(result["worker_cpu"]-charged) < 1e-7 and
                result["panels"] == sum(t["n"] for t in tables), "archived outcome")
        prior = sha(OUT/(w+"_REPAIR.json"))
        stages[w] = dict(sha=prior, panels=result["panels"], chunks=len(proofs),
                         worker_cpu=charged, verify_cpu=time.process_time()-start)
        print(w, stages[w], flush=True)
    dest = OUT/"G_REPAIR_AUDIT.json"
    require(not dest.exists(), "already recorded")
    save(dest,dict(caveat=CAVEAT, packet=PACKET, registration=token, original=repair.CONTROL,
                   stages=stages, checked=utc()))


if __name__=="__main__":
    with q.exclusive(HOME/"G-repair-audit.lock"):
        check()
