"""This is a demonstration in a made world, not evidence about people."""
import time
from collections import defaultdict
from pathlib import Path

from runners import audit_v37, run_v37 as q
from ghostscale.validation.soundingline.v37 import calibrate as cal
from ghostscale.validation.soundingline.v37.base import (
    CAVEAT, HOME, OUT, PACKET, ROOT, archive, authorize, read, require, save, sha, utc)


def compare_saved(old, current, total):
    digests=[]
    for i in range(total):
        filename=f"{i:04d}.json"
        original=sha(old/filename)
        require(original==sha(current/filename), f"prior cell mismatch {i}")
        digests.append(original)
    return q.seal(digests)


def verify():
    """Reconstruct E through the interrupted batch without writing into the run."""
    authorize()
    cpu=time.process_time()
    saved=HOME/"recovery-20261221-1830"
    old=saved/"waves/E"
    active=HOME/"waves/E"
    plan=read(old/"spec.json")
    token=q.seal(plan)
    before=read(old/"STATUS.json")
    tail=read(old/"STATUS.json.66320.part")
    now=read(active/"STATUS.json")
    require(token==read(old/"seal.json")["id"]==tail["id"]==before["id"]==now["id"] and
            read(OUT/"plans/E.json")==dict(plan,identity=token) and
            before["complete"]==101220 and tail["complete"]==101240 and
            now["complete"]>=101260 and now["created"]>before["created"], "checkpoint")
    q.check(plan,token,ROOT)
    q.check(plan,token,HOME/"capsules"/token)
    require(plan["keys"]==q.seal(read(old/"keys.json"))==q.seal(read(active/"keys.json")),
            "stream ledger")
    root=archive()/"E"/token
    items=read(saved/"E-tail-before.json")
    require(len(items)==57 and sum(r["length"]==0 for r in items)==52,"inventory")
    damaged=set()
    for r in items:
        old_path=root/r["chunk"]/"try-000"/r["file"]
        if r["length"]==0:
            damaged.add(r["chunk"])
            if r["file"]=="complete.json":
                old_path=old_path.with_name("outage-empty-complete.json")
        require(old_path.stat().st_size==r["length"] and sha(old_path)==r["sha"].lower(),
                "original attempts retained")
    require(len(damaged)==14,"retry range")
    results=[]
    previous_cpu=0.
    retry_cpu=0.
    cells=defaultdict(list)
    for j in range(5063):
        i,k=divmod(j,10)
        start=k*20
        key=f"{i:04d}-{start:03d}"
        directory=root/key
        receipt,=directory.glob("*/complete.json")
        require(receipt.parent.name==("try-001" if key in damaged else "try-000"), "attempt mismatch")
        proof,rows=q.resolve(receipt.parent,token,i,start,start+20)
        lease=read(receipt.with_name("identity.json"))
        require(all(lease[k]==proof[k] for k in ("cell","id","start","stop")) and
                lease["created"]==(now if key in damaged else before)["created"], "lease")
        cell,n=plan["cells"][i]
        calls=[audit_v37.independent("E",r,cell,plan["qualification"]) for r in rows]
        require(q.seal(calls)==proof["decisions"],"decisions")
        cells[i].extend(calls)
        results.append(sha(receipt))
        if key in damaged:
            retry_cpu+=proof["cpu"]
        else:
            previous_cpu+=proof["cpu"]
        if j%500==499:
            print("checked",20*(j+1),"panels",flush=True)
    require(len(cells)==507 and len(cells[506])==60, "coverage")
    for i in range(506):
        require(cal.tally(cells[i])==read(old/"cells"/f"{i:04d}.json")["counts"],"saved count")
    totals=compare_saved(old/"cells",active/"cells",506)
    require(tail["cpu"]>=previous_cpu,"accounting")
    return dict(caveat=CAVEAT,packet=PACKET,registration=token,verified=utc(),
                previous_complete=before["complete"],last_written=tail["complete"],
                surviving_panels=100980,regenerated_panels=260,interrupted_new_panels=20,
                checked_panels=101260,checked_pairs=len(results),receipts=q.seal(results),
                unchanged_complete_cells=506,cell_digests=totals,empty_files=52,attempts_retained=14,
                previous_cpu=tail["cpu"],surviving_cpu=previous_cpu,
                lost_receipt_cpu=tail["cpu"]-previous_cpu,new_attempts_cpu=retry_cpu,
                audit_cpu=time.process_time()-cpu,
                limit="Old panel bytes for the damaged groups cannot be compared. "
                      "Forty previously completed panels had no surviving full-cell totals. "
                      "The final unfinished attempt had no reliable timing receipt.")


if __name__=="__main__":
    with q.exclusive(HOME/"restore-audit.lock"):
        dest=OUT/"E_RECOVERY.json"
        require(not dest.exists(),"already verified")
        evidence=verify()
        save(dest,evidence)
        print(evidence,flush=True)
