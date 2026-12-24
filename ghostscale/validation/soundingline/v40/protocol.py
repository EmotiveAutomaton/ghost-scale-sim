"""This is a demonstration in a made world, not evidence about people."""

import contextlib
import hashlib
import json
import os
import shutil
import struct
import time
import zlib
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import numpy as np
import psutil
from threadpoolctl import threadpool_info
from . import WARNING, BUILD, matched_windfalls as f
from .matched_windfalls import require

ROOT = Path(__file__).resolve().parents[4]
SRC = Path(__file__).resolve().parent
DOC = ROOT / "docs/versions/v40-unfamiliar-obstacle-and-matched-windfalls/"
OUT = ROOT / "results/v40"
HOME = ROOT.parent / ".local/v40"
LEAF = ROOT / "docs/exchange/NS1/G/dec23b/"
ORDER = ("J1", "J2", "J3", "J4", "R1", "R2", "R3")
FILES = dict(
    zip(
        ORDER,
        (
            "J1_CELLS",
            "J2_TRANSFER",
            "J3_TRAJECTORIES",
            "J4_INVERTED",
            "R1_GRID",
            "R2_PARTIAL",
            "R3_NOISY",
        ),
    )
)
PACKET = "c2621911846a247aca5e6dff42b4ba7b66af9b17f7f64c9f8523feda6fda87b8"


def utc():
    return datetime.now(timezone.utc).isoformat()


def encode(obj):
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=lambda v: v.tolist(),
    ).encode()


def digest(b):
    return hashlib.sha256(b).hexdigest()


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def space(n=0):
    while shutil.disk_usage(ROOT).free < 32 * 2**30 + n + 2**20:
        time.sleep(20)


def write(path, data, immutable=True):
    buf = data if isinstance(data, bytes) else encode(data) + b"\n"
    if path.exists():
        if path.read_bytes() == buf:
            return
        require(not immutable, "sealed file changed " + str(path))
    space(len(buf))
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as handle:
        space(len(buf))
        handle.write(buf)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def page(path, title, lines, warrant="DESCRIPTIVE ONLY"):
    write(
        path,
        (
            "\n".join(
                [
                    WARNING,
                    "",
                    "# " + title,
                    "",
                    warrant,
                    "",
                    "## What follows from the build",
                    "",
                    BUILD,
                    "",
                    *lines,
                ]
            ).strip()
            + "\n"
        ).encode(),
        False,
    )


@contextlib.contextmanager
def owner():
    space()
    HOME.mkdir(exist_ok=True, parents=True)
    with (HOME / "owner.lock").open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def resources():
    pools = [item["num_threads"] for item in threadpool_info()]
    require(all(v == 1 for v in pools) and os.environ["CUDA_VISIBLE_DEVICES"] == "-1", "resource guard")
    require(os.name != "nt" or psutil.Process().nice() == psutil.BELOW_NORMAL_PRIORITY_CLASS, "priority")
    return dict(threads=pools, priority="BelowNormal", workers=1, accelerator=False)


def pulse(state, **details):
    proc = psutil.Process()
    write(
        HOME / "STATUS.json",
        dict(
            pid=proc.pid,
            created=proc.create_time(),
            heartbeat=utc(),
            state=state,
            cpu=time.process_time(),
            **details,
        ),
        False,
    )


def addresses(u):
    if u == "J1":
        for h, e, w, o in product((1, 2), range(2), (1, 2), range(4)):
            k = (2, 0, h, e, w, o, 200)
            for m in (1, 8):
                yield ("zero", *k, m)
            yield ("fungible", *k, 4)
        for b, o, (h, e), w in product((0.5, 1.0, 1.5, 3.0), range(4), f.pairs(2), (1, 2)):
            yield ("dose", b, 2, 0, h, e, w, o, 200, 8, -1)
    for key in f.cells(u):
        if u == "J1":
            g, r, h, e, w, o, n, m, held = key
            for s in (0, 1, 2, "inference"):
                yield (*key, s)
            if w == 1:
                yield (*key, "crn")
            if g == 2 and r == 0 and w and m == 8 and n == 200:
                yield (*key, "interaction")
        elif u == "J2":
            yield key
            if key[2:7] == (1, 0, 0, 1, 200) and key[-1] == 2:
                yield (*key, "cluster")
        elif u == "J3":
            yield key
        elif u == "J4":
            yield key
            yield (*key, "boot")
        elif u == "R1":
            for h, e in f.pairs(3):
                yield (*key, h, e)
        elif u == "R2":
            for m in (6, 8):
                yield (*key, m)
        else:
            for arm, m in product((1, 2), (4, 8)):
                yield (*key, arm, m)


def streams():
    # Each complete tuple indexes one unique fixed-width CRC32 message.
    used = set()
    lookup = {}
    proof = hashlib.sha256()
    for split, u in product(("pilot", "primary"), ORDER):
        lookup[split, u] = {}
        for addr in addresses(u):
            num = len(used)
            seed = zlib.crc32(b"V40/J/" + struct.pack(">I", num))
            require(seed not in used and addr not in lookup[split, u], "stream overlap")
            lookup[split, u][addr] = seed
            used.add(seed)
            proof.update(encode([split, u, addr, num, seed]) + b"\n")
    return lookup, dict(
        count=len(used), sha256=proof.hexdigest(), method="CRC32 V40/J/ + big-endian uint32 roster index"
    )


def inputs():
    names = [
        ROOT / "runners/run_v40.py",
        OUT / "T0.json",
        *(DOC / (k + ".md") for k in ("PACKET", "DESIGN_CHECK", "GPT_PREFLIGHT_REVIEW", "README")),
        *SRC.rglob("*.py"),
    ]
    return {x.relative_to(ROOT).as_posix(): sha(x) for x in sorted(names)}


def register():
    import importlib.metadata as md

    require(sha(DOC / "PACKET.md") == PACKET == read(OUT / "T0.json")["packet"], "wrong packet")
    lookup, record = streams()
    body = dict(
        version="V40",
        packet=PACKET,
        files=inputs(),
        streams=record,
        participants=200,
        layouts={u: len(list(f.cells(u))) for u in ORDER},
        pilots=40,
        primary=200,
        grid=500,
        resamples=2000,
        resources=resources(),
        floor_GiB=32,
        deadline=None,
        cpu_cap=None,
        versions={
            key: md.version(key)
            for key in ("numpy", "scipy", "inferactively-pymdp", "threadpoolctl", "psutil")
        },
    )
    write(OUT / "MANIFEST.json", body)
    return lookup, digest(encode(body))


class Phase:
    def __init__(self, unit, split, lookup, out, pass_name):
        self.unit = unit
        self.split = split
        self.pilot = split == "pilot"
        self.pass_name = pass_name
        self.n = 40 if self.pilot else 500 if unit == "R1" else 200
        self.seeds = lookup[split, unit].copy()
        self.out = out
        self.codec = zlib.compressobj(1)
        self.last = 0.0
        self.buf = bytearray()
        self.count = len(list(f.cells(unit)))

    def rng(self, k):
        return np.random.default_rng(self.seeds.pop(k))

    def raw(self, a):
        x = np.asarray(a)
        if x.dtype.kind in "iu" and x.itemsize > 1:
            x = x.astype("<u2")
        x = np.ascontiguousarray(x)
        header = encode((x.shape, x.dtype.str)) + b"\n"
        self.buf += self.codec.compress(header)
        self.buf += self.codec.compress(x.data)
        if len(self.buf) > 2**20:
            self.flush()

    def flush(self):
        space(len(self.buf))
        self.out.write(self.buf)
        self.buf.clear()

    def tick(self, i):
        if time.monotonic() - self.last >= 10:
            pulse(
                "running",
                unit=self.unit,
                split=self.split,
                phase=self.pass_name,
                layout=i,
                total=self.count,
            )
            self.last = time.monotonic()

    def finish(self, payload):
        if not self.pilot:
            require(not self.seeds, "unused registered streams")
        self.buf += self.codec.compress(b"REPORT\n" + payload)
        self.buf += self.codec.flush()
        self.flush()
        self.out.flush()
        os.fsync(self.out.fileno())


def run_one(token, lookup, u, split, pass_name, fn):
    folder = HOME / token / split / u
    space()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (pass_name + ".z")
    meta = folder / (pass_name + ".json")
    if meta.exists():
        row = read(meta)
        require(sha(path) == row["sha256"] and row["registration"] == token, "corrupt receipt")
        require(sha(folder / (pass_name + ".table")) == row["table"], "table changed")
        return row
    temp = folder / (pass_name + ".building")
    start = time.process_time()
    wall = time.monotonic()
    with temp.open("wb") as handle:
        phase = Phase(u, split, lookup, handle, pass_name)
        phase.tick(0)
        data = fn(phase)
        data.update(unit=u, registration=token, panels=phase.n, participants=200, split=split)
        data["digest"] = digest(encode(data))
        payload = encode(data)
        phase.finish(payload)
    if path.exists():
        require(sha(path) == sha(temp), "interrupted evidence mismatch")
    else:
        os.replace(temp, path)
    write(folder / (pass_name + ".table"), payload)
    receipt = dict(
        registration=token,
        unit=u,
        split=split,
        phase=pass_name,
        panels=phase.n,
        sha256=sha(path),
        table=digest(payload),
        bytes=path.stat().st_size,
        resources=resources(),
        cpu=time.process_time() - start,
        seconds=time.monotonic() - wall,
    )
    write(meta, receipt)
    print(u, split, pass_name, round(receipt["cpu"], 2), receipt["sha256"][:16], flush=True)
    return receipt


def verify_pair(token, unit, split):
    folder = HOME / token / split / unit
    a, b = [read(folder / (name + ".json")) for name in ("original", "replay")]
    require(a["sha256"] == b["sha256"] and a["table"] == b["table"], "replay digest mismatch")
    with (folder / "original.z").open("rb") as x, (folder / "replay.z").open("rb") as y:
        while True:
            left = x.read(2**20)
            right = y.read(2**20)
            require(left == right, "byte mismatch")
            if not left:
                break
    data = read(folder / "original.table")
    require(a["table"] == digest(encode(data)) and data["registration"] == token, "reconstruction")
    if split == "primary":
        write(OUT / (FILES[unit] + ".json"), data)
    return dict(
        unit=unit,
        split=split,
        matched=True,
        original=a["sha256"],
        replay=b["sha256"],
        table=a["table"],
        bytes=a["bytes"],
        panels=a["panels"],
        cpu=a["cpu"] + b["cpu"],
    )
