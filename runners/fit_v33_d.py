"""One below-normal V33 D worker. Use only from the bounded dispatcher."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for name in ("OMP", "MKL", "OPENBLAS", "NUMEXPR", "NUMBA"):
    os.environ[name + "_NUM_THREADS"] = "1"

import psutil
if os.name == "nt":
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)

from ghostscale.validation.soundingline.v33.diaries import bind, maker as m, row, op_pairs

ROOT = Path("../.local/v33/D")
SCIENCE = Path(m.__file__).parent


def scientific_files():
    return [*sorted(SCIENCE.glob("*.py")), SCIENCE / "binding.json", Path(__file__),
            Path("runners/check_v33_d.py"), Path("docs/versions/v33-two-agents/ADDENDUM_D.md"),
            ROOT / "controls.json"]


def pins():
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in scientific_files()}


def save(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, allow_nan=False, separators=(",", ":"))


def digest(z):
    return hashlib.sha256(json.dumps(z, sort_keys=True, allow_nan=False).encode()).hexdigest()


def main(job, limit):
    # Job numbers have a fixed mapping and never change when the count falls.
    cell_id, index = divmod(job, 20)
    cell = m.CELLS[cell_id]
    capsule = json.loads((ROOT / "pins.json").read_bytes())
    if not __debug__ or pins() != capsule or not 0 <= job < 280 or (cell.startswith("D7") and index >= 10):
        raise RuntimeError("Bad roster or altered inputs")
    stem = ROOT / f"{job:03d}"
    meter = stem.with_suffix(".meter")
    save(stem.with_suffix(".start"), dict(pid=os.getpid(), created=psutil.Process().create_time(),
                                          limit=limit, cell=cell, index=index, start=time.time()))

    def progress(draw):
        cpu = time.process_time()
        meter.write_text(f"{cpu:.3f} {cut} {k} {draw} {time.time()}")
        if cpu + 5 >= limit:
            raise RuntimeError("CPU reservation exhausted")

    key = m.seed(cell, index)
    f = m.make(cell, key)
    sha = m.frame_hash(f)
    errors = m.check_frame(f, cell)
    repeated = m.make(cell, key)
    assert m.frame_hash(repeated) == sha
    if cell == "D0":
        assert m.frame_hash(m.make("D2 .00", key)) == sha
        assert m.frame_hash(m.make("D5", key, friction=0)) == sha
    pairs = bind.adjacent(f)[1]
    replay = bind.adjacent(repeated)[1]
    assert pairs.equals(replay) and len(pairs) * 3 == 2 * len(f)
    cuts, times = {}, {}
    for cut in (("all", "clean") if index < 10 else ("all",)):
        cells = {}
        begin = time.process_time()
        for k in m.FEEL:
            progress(0)
            z = row.compare(op_pairs, row.split(pairs, k, cut, m.FLOORS), 200, progress)
            # Refit both point estimates on a fresh generation, through the same row.
            repeat = row.compare(op_pairs, row.split(replay, k, cut, m.FLOORS), 0)
            for side in ("forward", "mirror"):
                assert digest(z[side]) == digest(repeat[side])
            cells[k] = z
        cuts[cut] = dict(cells=cells, reading=row.reading(cells))
        times[cut] = time.process_time() - begin
    assert pins() == capsule
    record = dict(cell=cell, index=index, seed=key, reports=len(f), pairs=len(pairs), errors=errors,
                  replay_sha256=sha, point_replay=True, cuts=cuts, output_sha256=digest(cuts),
                  fit_seconds=times, cpu_seconds=time.process_time())
    save(stem.with_suffix(".json"), record)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
