"""Measure saturation on the excluded low-noise pilot. No scoring or primary access."""
import time
from runners.run_v35 import LOCAL, OUT, priority, slot, write, ledger, admit, digest
import shutil

def diagnose():
    priority()
    with slot(LOCAL):
        from ghostscale.validation.soundingline.v35 import rates,extend
        import numpy as np
        bill=LOCAL/"cost"/"rate-support-diagnostic.json"
        admit(time.time(),60,ledger(),"repairs","check",shutil.disk_usage(LOCAL).free)
        write(bill,dict(account="repairs",charged=60,state="reserved"),new=True)
        try:
            extend.measure("pilot",0,.25)
        except ValueError as err:
            if str(err)!="requested rate lacks support":
                raise
            tb=err.__traceback__
            while tb.tb_next is not None:
                tb=tb.tb_next
            frame=tb.tb_frame
            assert frame.f_code==rates.channel.__code__
            dist=frame.f_locals["dist"]
            def achieved(beta):
                p=np.exp(-beta*dist)
                return rates.information(p/p.sum(1,keepdims=True))
            info={str(v):achieved(v) for v in (32,64,128,256,512,1024,2048,4096,65536,1e8)}
            closest=np.argmin(dist,axis=1)
            result=dict(unit="X00-1",scope="excluded pilot",n=len(dist),target=1.,
                bins=np.bincount(closest,minlength=16).tolist(),information=info,
                observed_max=max(achieved(v) for v in np.geomspace(.001,1.e8,300)),
                source=digest("runners/diagnose_v35_rate.py"),initial_upper=256)
            write(OUT/"extensions"/"RATE_DIAGNOSTIC.json",result,new=True)
            write(bill,dict(account="repairs",charged=time.process_time()+2,state="complete"))
            print(result)
            return
        raise AssertionError("pilot did not reproduce the recorded issue")


if __name__=="__main__":
    diagnose()
