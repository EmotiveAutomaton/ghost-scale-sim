"""Stable input keys, atomic files and shared observation contracts."""
import hashlib
import json
import os
import time
import zlib
from pathlib import Path

PACKET = "2735169d4fbd5f16d9ebac614f12a8bdfd02595054f85e2dcd715c18efbfa777"
PARENT = "073e7b58c02f7889017bdea53d0caf53e7778ccd"
T0 = 1797677577.5745643
START, PARK, FREEZE, DUE = 1797775200, 1797780600, 1797783300, 1797786000
BUDGET = {"science": 204*3600, "protected": 36*3600}
PANELS = {"pilot": (1, 1, 40), "screen": (4, 4, 25), "primary": (16, 16, 50)}
TRANSFERS = ("graph", "roles")
FAMILIES = "ABCDEFGHI"
LIMIT = 16 * 2**30
FLOOR = 30 * 2**30
CAVEAT = "This is a demonstration in a made world, not evidence about people."
SEEDS = {}


def plain(x):
    if hasattr(x, "tolist"):
        return x.tolist()
    raise TypeError(type(x))


def encode(x):
    return json.dumps(x, default=plain, sort_keys=True, allow_nan=False,
                      separators=(",", ":"), ensure_ascii=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return digest(Path(path).read_bytes())


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    with part.open("wb") as f:
        f.write(encode(record) + b"\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)


def seed(family, split, layout, stream, replicate):
    key = encode(["V36", family, split, layout, stream, replicate])
    number = zlib.crc32(key)
    if SEEDS.setdefault(number, key) != key:
        raise ValueError("CRC32 stream collision")
    return number


def rng(*key):
    import numpy as np
    return np.random.default_rng(seed(*key))


def validate(entry, expected):
    if set(entry) != set(expected) or any(entry[k] != v for k, v in expected.items()):
        raise ValueError("stale or mismatched binding")


def admit(now, used, charge, free, retained, workers, cutoff=START):
    if not T0 <= now < cutoff or now + sum(charge.values()) > PARK:
        raise ValueError("clock")
    if workers not in (1, 2):
        raise ValueError("share")
    if free < FLOOR + LIMIT - retained or retained >= LIMIT - 32*2**20:
        raise ValueError("storage")
    for k, ceiling in BUDGET.items():
        if min(used[k], charge[k]) < 0 or used[k] + charge[k] > ceiling:
            raise ValueError("budget")


def ensure_live():
    if time.time() >= PARK or os.environ.get("V36_STOP") and Path(os.environ["V36_STOP"]).exists():
        raise InterruptedError("park or stop flag")


def check_trace(rows, n):
    import numpy as np
    if not {"candidate", "rival"} <= rows.keys():
        raise ValueError("missing pair")
    for k, value in rows.items():
        v = np.asarray(value, float)
        if v.shape != (n,) or not np.isfinite(v).all():
            raise ValueError(f"bad observations in {k}")
    return {k: float(np.mean(v)) for k, v in rows.items()}
