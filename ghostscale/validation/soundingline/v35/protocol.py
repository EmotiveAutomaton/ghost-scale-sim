"""Fixed V35 unit IDs, clock and serialization. No numerical imports here."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import zlib

DOC = Path("docs/versions/v35-search-and-control")
OUT = Path("results/v35")
SRC = Path("ghostscale/validation/soundingline/v35")
LOCAL = Path("../.local/v35")
OPEN = "4847575e405d223c9049217dd2c5edb9fb6cb521"
NOTICE = "This is a demonstration in a made world, not evidence about people."
UNITS = dict(A="source envelope", B="history swap reset", C="anchor paid corners",
             D="share rate return", E="end clone rescue", F="value body scale",
             G="partner rule praise", H="inherit", I="reader assist names")
IDS = [f+"-"+k for f, ks in UNITS.items() for k in ks.split()]
LIMIT = dict(ABC=36, DEF=44, GHI=32, repairs=12, protected=20)
CUTOFF = dict(starts=1797775200, science=1797780600, results=1797783300, due=1797786000)
PHASES = ("check", "pilot", "primary", "replay", "verify")
RESERVE = 2*2**30


def now():
    return datetime.now(timezone.utc).isoformat()


def seed(f, phase, world, stream, replicate=0):
    return zlib.crc32(json.dumps(["V35", f, phase, world, stream, replicate],
                                 separators=(",", ":")).encode())


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True,
                       separators=(",", ":"), default=lambda v: v.tolist())+"\n").encode()


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_bytes())


def write(p, value, *, new=False):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = value if isinstance(value, bytes) else encode(value)
    tmp = p.with_name(p.name+f".{os.getpid()}.part")
    with tmp.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if new:
        if p.exists():
            raise FileExistsError(p)
        tmp.rename(p)
    else:
        tmp.replace(p)


def admit(clock, seconds, prior, account, phase, free):
    boundary = CUTOFF["results" if phase == "verify" else "science"]
    if phase in ("pilot", "primary", "check") and clock >= CUTOFF["starts"]:
        raise RuntimeError("new science frozen")
    if clock+seconds >= boundary:
        raise RuntimeError("insufficient wall time")
    if free < 30*2**30 + RESERVE:
        raise RuntimeError("metadata and evidence reserve")
    if prior.get(account, 0)+seconds > LIMIT[account]*3600 or sum(prior.values())+seconds > 144*3600:
        raise RuntimeError("CPU limit")
    return True
