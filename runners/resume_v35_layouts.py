"""Continue independent layout cells after recorded rate support failures."""
from runners import run_v35_extensions as supervisor
from runners.run_v35 import slot, priority, receipt, payload, ledger
from ghostscale.validation.soundingline.v35.protocol import LOCAL, PHASES, read, write, digest, encode, now


def hold(key):
    attempts=[read(p) for p in (LOCAL/"cost").glob(key+"_*.json")]
    for v in attempts:
        if v["state"]!="failed":
            continue
        log=LOCAL/"extra"/key/v["id"]/"worker.log"
        if not log.read_text(errors="replace").rstrip().endswith("ValueError: requested rate lacks support"):
            raise RuntimeError("unexpected failure requires review")
        return dict(job=key,phase=v["phase"],state="held",reason="one-bit transmission unsupported",
                    charge=v["charged"],source=read(log.parents[1]/"pins.json"),failure_sha256=digest(log))
    return None


def run():
    priority()
    assert __debug__
    with slot(LOCAL):
        ledger()
        progress=supervisor.collect_progress()
        held={}
        for key in progress["pending"]:
            if not key.startswith("X"):
                raise RuntimeError("unexpected work")
            info=hold(key)
            if info:
                held[key]=info
                continue
            root=supervisor.freeze(key)
            try:
                for phase in PHASES:
                    supervisor.phase_run(key,phase,root)
            except RuntimeError:
                info=hold(key)
                if not info:
                    raise
                held[key]=info
                print("HELD",key,info["phase"],flush=True)
            else:
                phases=[receipt(root,p) for p in PHASES]
                data=payload(root,"primary")
                v=dict(verified=True,job=key,source=read(root/"pins.json"),aggregate=phases[2]["aggregate"],
                       checks=payload(root,"check"),reconstruction=payload(root,"verify"),
                       phases=[{k:x[k] for k in ("phase","cpu","seconds","pools","gpu","priority","aggregate")}
                               for x in phases])
                for label,obj in (("CELLS",data),("VALIDITY",v)):
                    path=supervisor.STORE/f"{key}_{label}.json"
                    if path.exists():
                        assert path.read_bytes()==encode(obj)
                    else:
                        write(path,obj,new=True)
                assert supervisor.verified(key)
            write(supervisor.STORE/"HELD.json",held)
            supervisor.collect_progress()
        progress=supervisor.collect_progress()
        assert set(progress["pending"])==set(held)
        progress.update(held=held, pending=[], projected_remaining_measured_work_seconds=0,
                        threefold_inventory_shortfall_seconds=3*progress["remaining_science_start_seconds"],
                        recovery_driver=digest("runners/resume_v35_layouts.py"))
        write(supervisor.STORE/"QUEUE.json",progress)
        write(supervisor.STORE/"HELD.json",held)
        write(LOCAL/"STATUS.json",dict(state="layout endpoint",finished=now(),verified=progress["verified"],
                                      held=list(held),gear=1))
        print("Verified",len(progress["verified"]),"held",len(held),ledger(),flush=True)


if __name__=="__main__":
    run()
