"""This is a demonstration in a made world, not evidence about people."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

for name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"
os.environ.update(
    CUDA_VISIBLE_DEVICES="-1",
    JAX_PLATFORMS="cpu",
    MPLCONFIGDIR=str(Path(__file__).resolve().parents[2] / ".local/v40/mpl"),
)

import psutil

if os.name == "nt":
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
else:
    os.nice(10)

from ghostscale.validation.soundingline.v40 import protocol as p, report as rep, matched_windfalls as f
from ghostscale.validation.soundingline.v40 import (
    unfamiliar_transfer as tr,
    dynamics,
    extensions,
    reproduce_v40,
)
from ghostscale.validation.soundingline.v40.matched_windfalls import require

ENGINES = dict(
    J1=tr.first,
    J2=tr.transfer,
    J3=dynamics.run_panels,
    J4=tr.inverted,
    R1=extensions.execute,
    R2=extensions.execute,
    R3=extensions.execute,
)


def check(token):
    start = time.process_time()
    rec = dict(test=f.j0(), dynamics=dynamics.check_clock(), registration=token)
    p.write(p.OUT / "J0.json", rec)
    item = dict(
        state="stdlib-verified",
        warrant="UNIT TEST",
        error=max(rec["test"]["legacy_max"], rec["dynamics"]["error"]),
        result=p.sha(p.OUT / "J0.json"),
    )
    print("J0", item, "CPU", time.process_time() - start, flush=True)
    return item


def stage(token, lookup, u, split):
    for pass_name in ("original", "replay"):
        p.run_one(token, lookup, u, split, pass_name, ENGINES[u])
    proof = p.verify_pair(token, u, split)
    p.write(p.OUT / "receipts" / f"{u}_{split}.json", proof)
    return proof


def work(stop):
    token = None
    with p.owner():
        try:
            token = None
            p.pulse("preflight")
            # Load the legacy stack before recording the numerical library roster.
            dynamics.check_clock()
            lookup, token = p.register()
            print("registration", token, flush=True)
            book = {"J0": check(token)}
            rep.status(token, book)
            if stop == "J0":
                p.pulse("verified exact", plan=token)
                return
            for u in p.ORDER:
                receipt = stage(token, lookup, u, "pilot")
                book[u] = dict(receipt, state="piloted")
                rep.status(token, book)
            bind = rep.inventory(token, book)
            if stop == "pilot":
                p.pulse("piloted", plan=token)
                return
            verification = {}
            for u in p.ORDER:
                require(p.inputs() == p.read(p.OUT / "MANIFEST.json")["files"], "source drift")
                rec = stage(token, lookup, u, "primary")
                book[u] = dict(rec, state="replayed")
                p.pulse("checking", plan=token, unit=u)
                if u in ("J1", "J2"):
                    data = rep.get(u)
                    try:
                        verification[u] = reproduce_v40.inspect(data, u)
                        if u == "J1":
                            require(data["controls"]["passed"], "null control")
                    except Exception as err:
                        book[u].update(warrant="INSTRUMENT FAILED", state="failed check")
                        rep.status(token, book)
                        p.page(
                            p.OUT / (u + "_DIAGNOSIS.md"),
                            u + " diagnosis",
                            [str(err), "", str(data.get("controls", {}).get("calls", []))],
                            "INSTRUMENT FAILED",
                        )
                        raise
                    book[u].update(error=verification[u]["maximum"], state="stdlib-verified")
                    del data
                if u == "J3":
                    book[u].update(error=rep.get(u)["clock"]["error"])
                rep.status(token, book)
                if u == "J4":
                    verification["maximum"] = max(verification[v]["maximum"] for v in ("J1", "J2"))
                    p.write(p.OUT / "STDLIB.json", verification)
                    rep.report(token, book, verification)
                    if stop == "J4":
                        p.pulse("primaries", plan=token)
                        return
            p.pulse("closing", plan=token)
            require(p.inputs() == p.read(p.OUT / "MANIFEST.json")["files"], "closing source drift")
            for u in p.ORDER:
                for split in ("pilot", "primary"):
                    require(
                        p.verify_pair(token, u, split)
                        == p.read(p.OUT / "receipts" / f"{u}_{split}.json"),
                        "final reconstruction",
                    )
            path = p.OUT / "CLOSE.json"
            if not path.exists():
                now = datetime.now(timezone.utc)
                p.write(
                    path,
                    dict(
                        plan=token,
                        utc=now.isoformat(),
                        pacific=now.astimezone(ZoneInfo("America/Los_Angeles")).isoformat(),
                        book=p.digest(p.encode(book)),
                    ),
                )
            closed = p.read(path)
            require(closed["plan"] == token and closed["book"] == p.digest(p.encode(book)), "closure")
            z = rep.report(token, book, verification, closed)
            leaf = rep.inventory(token, book, closed, z)
            p.write(
                p.OUT / "VERIFY.json",
                dict(
                    plan=token,
                    closed=closed,
                    bind=bind,
                    leaf=leaf,
                    theory=p.sha(p.DOC / "THEORY_RETURN.md"),
                    report=p.sha(p.DOC / "J.md"),
                    verification=verification,
                    units=book,
                    panels_cpu=sum(
                        p.read(p.OUT / "receipts" / f"{u}_{s}.json")["cpu"]
                        for u in p.ORDER
                        for s in ("pilot", "primary")
                    ),
                ),
            )
            p.pulse("empty", plan=token, closed=closed)
            print("V40 complete", closed, flush=True)
        except BaseException as err:
            p.pulse("fault", plan=token, error=str(err))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--through", choices=("J0", "pilot", "J4", "all"), default="all")
    args = parser.parse_args()
    work(args.through)
