"""Read-only archive checks for the anonymous V36 calibration and interventions."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import math
import time

from ghostscale.validation.soundingline.v36.protocol import (
    BUDGET, LIMIT, PACKET, START, PARK, digest, encode, read, save, sha)
from runners import run_v36 as native
from runners.anonymous_v36 import ROOT, registration, qualification, reserve_streams
from runners.anonymous_v36_worker import models, require


def reconcile(reg, ledger, state, pilots_end):
    require(state["state"] == "drained" and not state["live"] and not state["held"]
            and not ledger["held"] and state["registered"] == state["finished"] == 256
            and state["excluded"] == 42 and state["gear"] == 2
            and state["registration"] == digest(encode(reg)), "incomplete study")
    require(len(ledger["finished"]) == 298 and ledger["primary_start"] >= pilots_end, "coverage")
    usage = reg["initial_used"].copy()
    usage["science"] += ledger["primary_start"] - pilots_end
    events = []
    for a in ledger["attempts"]:
        require(a["state"] in ("verified", "interrupted") and reg["created"] <= a["started"] < START
                and a["started"] <= a["ended"] <= PARK, "attempt timing")
        events.extend([(a["started"], 1), (a["ended"], -1)])
        check = sum(m["verify_cpu"] for m in a.get("measurements", []))
        require(a["charged"] == max(a["wall"], a.get("cpu", 0)) and 0 <= check <= a["charged"], "cost")
        usage["science"] += a["charged"] - check
        usage["protected"] += check
    live = 0
    for _, change in sorted(events):
        live += change
        require(0 <= live <= 2, "concurrency")
    for k in BUDGET:
        require(abs(usage[k] - ledger["used"][k]) < 1e-6 and usage[k] <= BUDGET[k], "charge drift")
    size = reg["prior_bytes"] + sum(a.get("bytes", 0) for a in ledger["attempts"])
    require(state["bytes"] == size < LIMIT and state["used"] == ledger["used"], "footprint")


def raw(row, n):
    """Rebuild all sums, support masks and the reversed numerator from individual worlds."""
    trace = row["trace"]
    width = len(trace)
    require(width in (12, 15) and len(row["means"]) == width and row["n"] == n, "width")
    for col, avg in zip(trace, row["means"], strict=True):
        require(len(col) == n and all(math.isfinite(x) for x in col)
                and abs(math.fsum(col) / n - avg) < 1e-10, "mean")
    for x in zip(*trace, strict=True):
        require(x[0] == x[2] and x[10] >= 0 and 0 <= x[11] <= 32 and int(x[11]) == x[11]
                and x[5] == (x[11] > 0) and (not x[5] or x[10] > 1e-12)
                and x[4] == x[5]*x[1] and x[9] == x[5]*x[7], "mask or rescue")
        require(x[5] or (x[3] == x[8] == 0 and (width < 15 or x[14] == 0)), "invalid empty")
        if width == 15:
            require(x[0] == x[6] and x[1] == x[7] and x[3] == x[8], "F first decision")
    out = dict(means=row["means"], held=row["held"])
    if width == 15:
        out["reverse_on_support"] = math.fsum(x*y for x,y in zip(trace[5],trace[13],strict=True))/n
    return out


def inspect_one(j, a, root, bulk, streams):
    from ghostscale.validation.soundingline.v36 import anonymous as op
    identity = digest(encode(j))
    receipt = read(root/"complete.json")
    lease = read(root/"lease.json")
    ident = read(root/"identity.json")
    require(a["job"] == j and a["exit"] == 0 and a["state"] == "verified" and
            a["identity"] == identity == lease["identity"] == receipt["identity"]
            and a["started"] <= lease["started"] + 1 and lease["started"] < START
            and lease["expires"] == PARK, "lease")
    require(receipt["pid"] == ident["pid"] == a["worker"] and receipt["created"] == ident["created"]
            and a["started"]-1 <= ident["created"] <= a["ended"] and set(receipt["pools"]) == {1}
            and receipt["cpu"] == a["cpu"] and receipt["timings"] == a["measurements"], "worker")
    m, = a["measurements"]
    require(m["identical"] and m["device_seconds"] == 0, "hardware or replay")
    q = read(root/"fit/payload.json")
    require(all(streams.get(k) == v for k,v in q["seeds"].items()), "seed outside manifest")
    data = models(j, bulk)
    if data:
        require(op.develop(j["group"], data, j["development"], j["dev_n"]) == j["alignment"],
                "development decision")
        rows = [raw(r, j["n"]) for r in q["rows"]]
    else:
        rows = q["rows"]
        for r in rows:
            require(0 <= r["coarse"] <= len(r["pairs"]) and
                    r["coarse_complete"] == (r["rank"] and r["coarse"] == r["k"]), "coarsening")
            require(r == op.challenge(j["group"],j["stream"],r["id"],j["n"]), "panel ruling")
    return dict(id=j["id"], group=j["group"], stage=j["stage"], rep=j["rep"],
                receipt=a["receipt_sha"], payload=m["sha256"], identity=identity,
                cpu=m["cpu"], n=m["n"], decision=digest(encode(j["alignment"])),
                parents=[v["model"] for v in j["parents"]], rows_sha=digest(encode(rows)),
                alignment=j["alignment"], rows=rows)


def audit(home, bulk):
    start = time.perf_counter()
    p = home/"anonymous"
    reg, ledger, target = registration(home, p, bulk, deep=True)
    status = read(p/"STATUS.json")
    reconcile(reg, ledger, status, read(p/"pilots_complete.json")["at"])
    manifest = read(ROOT/"ANONYMOUS_MANIFEST.json")
    pilots = qualification(reg, ledger)
    require(pilots == read(p/"qualified.json") and all(manifest[k] == v for k,v in pilots.items())
            and manifest["job_roster_sha256"] == digest(encode(reg["jobs"])), "public manifest")
    streams = reserve_streams(home)
    require(digest(encode(streams)) == reg["seed_digest"] == manifest["seed_digest"], "stream inventory")
    records = []
    for job in reg["jobs"]:
        a = ledger["finished"][job["id"]]
        records.append(inspect_one(job, a, target/a["relative"], bulk, streams))
    pins = [dict(id=r["id"], decision=r["decision"], parents=r["parents"]) for r in records
            if r["stage"] == "primary" and r["parents"]]
    require(pins == manifest["alignment_pins"] and len(pins) == 96, "unaligned parents")
    require(len({x["identity"] for x in records}) == len({x["payload"] for x in records}) == 298,
            "duplicate")
    stats = dict(packet=PACKET, registration=status["registration"], primary=256, excluded=42,
                 used=ledger["used"], bytes=status["bytes"],
                 attempts=Counter(a["state"] for a in ledger["attempts"]),
                 ended_utc=datetime.fromtimestamp(status["heartbeat"],timezone.utc).isoformat(),
                 verified_utc=datetime.now(timezone.utc).isoformat(), audit_seconds=time.perf_counter()-start)
    path = p/"checked.json"
    save(path, dict(stats=stats, records=records))
    save(p/"checked.sha.json", dict(sha=sha(path)))
    print(stats)


if __name__ == "__main__":
    native.priority()
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", required=True)
    parser.parse_args()
    home, bulk = native.paths()
    with native.owner(home/"owner.lock"):
        require(native.workers(home,2) > 0, "no slot")
        audit(home, bulk)
