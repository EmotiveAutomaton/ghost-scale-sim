"""Known answers, plain-only calibration, and independent zero-weight diaries."""
import os
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

for name in ("OMP", "MKL", "OPENBLAS", "NUMEXPR", "NUMBA"):
    os.environ[name + "_NUM_THREADS"] = "1"

import psutil
import numpy as np
from ghostscale.validation.soundingline.v33.diaries import bind, maker as m, op_pairs, row

ROOT = Path("../.local/v33/D")


def lower():
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)


def point(args):
    lane, i = args
    start = time.process_time()
    key = m.seed("D0", i, lane)
    opts = {"weights": np.zeros_like(m.W)} if lane == "zero" else {}
    f = m.make("D0", key, **opts)
    digest = m.frame_hash(f)
    assert digest == m.frame_hash(m.make("D0", key, **opts))
    errors = m.check_frame(f, "D0")
    pairs = bind.adjacent(f)[1]
    assert len(pairs) == 2 * len(f) // 3
    if lane == "zero":
        plain = m.frame_hash(m.make("D0", key))
        assert m.frame_hash(m.make("D2 .00", key)) == plain
        assert m.frame_hash(m.make("D5", key, friction=0)) == plain
    out = {}
    for cut in (("all", "clean") if lane == "zero" else ("all",)):
        out[cut] = []
        for k in m.FEEL:
            sets = row.split(pairs, k, cut, m.FLOORS)
            if lane == "tune":
                z = row.fit(op_pairs, row.matrices(sets)[0][0], None)[0]
                assert not z["void"]
                out[cut].append(z["counts"]["clusters_in_pairs"])
            else:
                z = row.compare(op_pairs, sets, 0)
                out[cut].append(z["contrasts"][row.PRIMARY]["ordered"]["difference"]["est"])
    return dict(seed=key, digest=digest, error=max(errors.values()), values=out,
                cpu=time.process_time() - start)


def main():
    lower()
    dest = ROOT / "controls.json"
    if dest.exists() or not __debug__:
        raise RuntimeError("Controls exist or checks disabled")
    op_pairs.selftest()
    for name, digest in m.BINDING["modules"].items():
        assert hashlib.sha256(Path(m.__file__).with_name(name).read_bytes()).hexdigest() == digest
    # A toy clock must not cross either a person boundary or a day boundary.
    trial = m.make("D0", m.seed("D0", 0, "clock")).iloc[:7].copy()
    trial["id"] = [1, 1, 1, 1, 2, 2, 2]
    trial["day"] = [1, 1, 1, 2, 1, 1, 1]
    trial["int_angry"] = [1, 2, 3, 4, 5, 6, 1]
    pairs = bind.adjacent(trial)[1]
    assert pairs.a_int_angry.tolist() == [1, 2, 5, 6] and pairs.b_int_angry.tolist() == [2, 3, 6, 1]
    actual = [m.BINDING["real"]["all"][k]["people"] for k in m.FEEL]
    assert actual == [998, 622]
    with ProcessPoolExecutor(max_workers=min(20, os.process_cpu_count()), initializer=lower) as pool:
        tuning = list(pool.map(point, [("tune", i) for i in range(20)]))
        means = np.mean([t["values"]["all"] for t in tuning], axis=0)
        print("Tuning", means, "targets", actual, flush=True)
        assert (abs(means / actual - 1) <= .10).all()
        zero = list(pool.map(point, [("zero", i) for i in range(20)]))
    null = {}
    for cut in ("all", "clean"):
        values = np.array([r["values"][cut] for r in zero])
        mean, se = values.mean(axis=0), values.std(axis=0, ddof=1) / np.sqrt(20)
        null[cut] = dict(mean=mean.tolist(), se=se.tolist(), passed=bool((abs(mean) <= 2 * se).all()))
    record = dict(spreads=m.SPREADS, people=means.tolist(), target=actual, null=null, tuning=tuning,
                  zero=zero, operator_selftest=True, clock=True, zero_effect_identities=20,
                  cpu_seconds=time.process_time() + sum(t["cpu"] for t in tuning + zero))
    with dest.open("x") as f:
        json.dump(record, f, allow_nan=False)
    print(null, "CPU", record["cpu_seconds"])
    assert all(v["passed"] for v in null.values())


if __name__ == "__main__":
    main()
