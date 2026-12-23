"""This is a demonstration in a made world, not evidence about people."""
import shutil
import time
from runners import resume_v37 as io, continue_v37 as m, run_v37 as q
from ghostscale.validation.soundingline.v37.base import (
    HOME, OUT, ROOT, CAVEAT, PACKET, archive, read, require, sha, utc)
from ghostscale.validation.soundingline.v37 import follow_scores as score
from runners.fit_v37_a import free_capacity

DIR=m.LOCAL/"A3"
BACKUP=m.LOCAL/"recovery/A3"
RECORD=OUT/"A3_IO.json"
OLD=79884
CREATED=1797951547.57344


def recover(spec,root):
    start=time.process_time()
    part=DIR/"STATUS.json.81576.part"
    s=read(part)
    old=read(DIR/"STATUS.json")
    adm=read(DIR/"pilot/admission.json")
    token=s["id"]
    require(adm.pop("id")==token==q.seal(adm)==old["id"] and adm["parent"]==root and
            old["state"]=="fault" and old["pid"]==s["pid"]==81576 and
            not q.alive(s["pid"],s["created"]) and old["complete"]==235 and
            s["complete"]==236 and s["stage"]==old["stage"]=="pilot","prefix identity")
    path=archive()/"continuation/A3/pilot"/token
    roster=spec["plans"]["A3"]["stages"]["pilot"]
    require(len(list(path.glob("*/*/complete.json")))==236 and not list(path.glob("*/*/failed.json")),
            "attempts")
    receipts=[]
    cpu=0.
    for seq in range(236):
        i,j=divmod(seq,40)
        receipt,=(path/f"{i:05d}-{j:03d}").glob("*/complete.json")
        proof,rows=q.resolve(receipt.parent,token,i,j,j+1)
        lease=read(receipt.parent/"identity.json")
        require(lease["id"]==token and lease["created"]==s["created"],"lease")
        score.verify("A3","pilot",roster[i][0],j,rows[0]["result"],{})
        receipts.append(sha(receipt))
        cpu+=proof["cpu"]
    require(cpu==s["cpu"] and receipts[-1]==s["last"]["sha"] and
            receipts[-2]==old["last"]["sha"],"counter")
    for file in [DIR/"STATUS.json",part,DIR/"worker.log",DIR/"pilot/admission.json"]:
        target=BACKUP/file.name
        if not target.exists():
            shutil.copyfile(file,target)
        require(sha(target)==sha(file),"history")
    evidence=dict(caveat=CAVEAT,packet=PACKET,parent=root,admission=token,phase="A3 pilot",
                  checked=utc(),cpu=cpu,verification_cpu=time.process_time()-start,verified_pairs=236,
                  recorded=235,receipts=q.seal(receipts),before=sha(DIR/"STATUS.json"),
                  pending=sha(part),last=receipts[-1],adapter=sha(io.REPORT),entry=sha(ROOT/"runners/reconcile_v37_a3.py"))
    m.fixed(RECORD,evidence)
    io.stable(DIR/"STATUS.json",dict(s,state="resume",receipt=sha(RECORD),heartbeat=utc()))
    print("A3 prefix checked",cpu,flush=True)


def main():
    with q.exclusive(m.LOCAL/"io.lock.a3"):
        m.capacity()
        spec,root=m.binding()
        require(root==io.check() and not RECORD.exists(),"registration")
        BACKUP.mkdir(parents=True,exist_ok=True)
        # Reuse the same boundary check. Only the retiring owner and the marker archive differ.
        io.OWNER,io.BORN=OLD,CREATED
        where=io.RECOVERY
        io.RECOVERY=BACKUP
        print("Waiting for worker boundary",flush=True)
        io.handover(root)
        io.RECOVERY=where
        with q.exclusive(HOME/"owner.lock"), q.exclusive(HOME/"build.lock"), q.exclusive(DIR/"worker.lock"):
            previous=q.status(HOME)
            require(previous["controller"]==OLD and not previous["active"] and
                    not q.alive(OLD,CREATED) and previous["registration"]==root and
                    previous["adapter"]==sha(io.REPORT),"ownership")
            m.capacity()
            m.fixed(BACKUP/"previous-owner.json",previous)
            while len(m.audits()) and (HOME/"floor-check/STATUS.json").exists():
                floor=q.status(HOME/"floor-check")
                if not q.alive(floor["pid"],floor["created"]) or free_capacity()["free"]>=1.5:
                    break
                time.sleep(5)
            recover(spec,root)
            m.fixed(BACKUP/"first-owner.json",read(where/"previous-owner.json"))
        io.dispatch(root)


if __name__=="__main__":
    main()
