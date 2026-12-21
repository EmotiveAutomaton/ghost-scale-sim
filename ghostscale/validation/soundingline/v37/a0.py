"""This is a demonstration in a made world, not evidence about people."""
import time

import numpy as np

from .base import ROOT, TRANSFERS, authorize, digest, encode, read, record, require, sha
from runners import run_v36 as parent
from ..v36 import protocol, world, fit


def replay():
    home,bulk = parent.paths()
    ledger = parent.loads(home)["finished"]
    tables = read(ROOT/"results/v36/A_CELLS.json")
    audit = {}
    for rate in ("rate1","core","rate3","rate4","rate0"):
        blocks = tables[rate+"-primary"]["blocks"]
        require(len(blocks)==16,"fit count")
        diffs, evidence = [], []
        for rep, b in enumerate(blocks):
            a = ledger[f"A-{rate}-primary-{rep:02d}"]
            job = a["job"]
            path = bulk/a["relative"]
            m, = a["measurements"]
            require(a["state"]=="verified" and a["identity"]==b["identity"]==digest(encode(job))
                    and sha(path/"complete.json")==a["receipt_sha"]
                    and sha(path/"fit/payload.json")==sha(path/"replay/payload.json")==m["sha256"],"A parent")
            payload = read(path/"fit/payload.json")
            model = payload["model"]
            require(payload["identity"]==a["identity"] and
                    digest(encode(model))==m["model_sha"]==payload["model_sha"],"weight pin")
            protocol.SEEDS.clear()
            pair = []
            for (layout,i),row in zip(((t,i) for t in TRANSFERS for i in range(16)),b["rows"],strict=True):
                require((layout,i,50)==(row["transfer"],row["block"],row["n"]),"panel order")
                t = world.make(job,layout,"held",i,50)
                values = []
                for k,field in (("joint","candidate"),("rival","rival")):
                    v = fit.test(t,model["arms"][model[k]]).mean()
                    require(abs(v-row["means"][field])<1e-10,"saved-seed comparison")
                    values.append(v)
                pair.append(values[1]-values[0])
            require(all(payload["seeds"].get(str(k))==v.decode() for k,v in protocol.SEEDS.items()),"seed tape")
            diffs.append(pair)
            evidence.append(dict(identity=a["identity"],payload=m["sha256"],model=m["model_sha"]))
        gains = np.asarray(diffs).reshape(16,2,16).mean((0,2))
        audit[rate] = dict(blocks=512,graph_roles=gains,proof=evidence)
        print(rate,gains,flush=True)
    return dict(kind="archived unit test",rates=audit,pass_check=True,
                source=sha(ROOT/"results/v36/A_CELLS.json"))


if __name__=="__main__":
    authorize()
    wall,cpu=time.perf_counter(),time.process_time()
    record("A0",replay(),wall,cpu)
