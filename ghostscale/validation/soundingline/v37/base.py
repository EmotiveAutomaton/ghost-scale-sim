"""This is a demonstration in a made world, not evidence about people."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
DOC = ROOT / "docs/versions/v37-made-world-calibrations"
OUT = ROOT / "results/v37"
HOME = ROOT.parent / ".local/v37"
PACKET = "e7b3969319fbc3374205a43a4db207508860ba67139df0f66a9c8391241f3073"
CAVEAT = "This is a demonstration in a made world, not evidence about people."
TRANSFERS = ("graph", "roles")
FLOOR = 30*2**30
KEYS = {}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def utc():
    return datetime.now(timezone.utc).isoformat()


def encode(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",",":"), default=lambda a:a.tolist()).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return digest(Path(path).read_bytes())


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
    with tmp.open("wb") as f:
        f.write(encode(data)+b"\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def stream(family, split, layout, name, rep):
    address = encode(["V37", family, split, layout, name, int(rep)])
    key = zlib.crc32(address)
    require(KEYS.setdefault(key,address)==address, "stream collision")
    return np.random.default_rng(key)


def archive():
    policy = read(HOME.parent/"STORAGE_POLICY.json")
    require(policy["owner_authorized"],"no archive")
    return Path(policy["evidence_root"])/"runs"/"v37-20261221"


def authorize():
    import psutil
    import threadpoolctl
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    require(sha(DOC/"PACKET.md")==PACKET and read(OUT/"MANIFEST.json")["packet"]==PACKET
            and (DOC/"DESIGN_CHECK.md").is_file(),"packet or design")
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1" and
            all(p["num_threads"]==1 for p in threadpoolctl.threadpool_info()),"processor contract")
    require(not (HOME/"STOP").exists(), "operator stop")
    require(shutil.disk_usage(ROOT).free > FLOOR and
            shutil.disk_usage(archive().parents[1]).free > FLOOR+2**30, "storage")


def record(name, result, wall, cpu):
    save(OUT/(name+".json"),dict(caveat=CAVEAT,packet=PACKET,design=sha(DOC/"DESIGN_CHECK.md"),
         finished=utc(),cpu_seconds=time.process_time()-cpu,wall_seconds=time.perf_counter()-wall,
         result=result))
