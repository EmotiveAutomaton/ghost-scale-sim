"""V33 D latent diary. Everything passed to AQ2 consists of reports."""
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
import pandas as pd

from . import bind, row

BINDING = json.loads(Path(__file__).with_name("binding.json").read_bytes())
FEEL = ("int_angry", "int_excluded")
FLOORS = {k: 1 for k in BINDING["levels"]}
W = np.array([[BINDING["real"]["all"][k]["forward"]["held_" + s]
               for s in row.SHORT] for k in FEEL])
SPREADS = (2.1, 3.3)
CELLS = ("D0", "D2 .20", "D2 .30", "D5", "D6", "D8", "D1", "D4", "D3",
         "D2 .10", "D2 .05", "D2 .40", "D7 2x", "D7 4x")
PEOPLE = 1678
LOAD = np.array([-.5, -.5, .5, .5, .5, .5])


def seed(cell, index, lane="main"):
    return zlib.crc32(json.dumps(["v33", "D", lane, cell, index], separators=(",", ":")).encode())


def targets(cell):
    p = np.array([BINDING["levels"][k]["shares"] for k in [*row.F, *FEEL]])
    if cell == "D3":
        for shares, floor in zip(p[-2:], (.60, .95)):
            shares[1:] *= (1 - floor) / (1 - shares[0])
            shares[0] = floor
    return p


def levels(values, shares):
    return 1 + np.searchsorted(np.quantile(values, np.cumsum(shares)[:-1]), values)


def standardize(v):
    return (v - v.mean(axis=0)) / v.std(axis=0)


def make(cell, key, *, friction=.15, weights=W, spreads=SPREADS):
    if cell not in (*CELLS, "D2 .00"):
        raise ValueError(cell)
    rng = np.random.default_rng(key)
    scale = {"D7 2x": 2, "D7 4x": 4}.get(cell, 1)
    days = rng.geometric(1 / (6.23 * scale), PEOPLE)
    who = np.repeat(np.arange(PEOPLE), days)
    n = len(who)
    day = np.arange(n) - np.repeat(days.cumsum() - days, days) + 1

    def part(count):
        return (rng.normal(size=(count, 1)) * LOAD +
                np.sqrt(1 - LOAD ** 2) * rng.normal(size=(count, 6)))

    base = np.sqrt(.3) * part(PEOPLE)[who] + np.sqrt(.2) * part(n)
    a = (rng.normal(size=(PEOPLE, 2)) * spreads)[who]
    extra = .5 * rng.normal(size=(n, 2)) if cell == "D8" else np.zeros((n, 2))
    p = targets(cell)
    x = np.empty((n, 3, 6), dtype=int)
    h = np.empty((n, 3, 2))
    d = float(cell.split()[1]) if cell.startswith("D2") else {"D6": .20, "D7": .10}.get(cell[:2], 0.)
    carry = np.zeros_like(a)
    for t in range(3):
        z = base + np.sqrt(.5) * part(n)
        z[:, [2, 4]] += extra
        if t and cell == "D4":
            z[:, 2:] += friction * standardize((h[:, t - 1] - a).mean(axis=1, keepdims=True))
        if t and cell in ("D5", "D6"):
            z[:, [2, 4]] += friction * standardize(h[:, t - 1] - a)
        for j in range(6):
            x[:, t, j] = levels(z[:, j], p[j])
        signal = (x[:, t] - 1) @ weights.T
        h[:, t] = a + signal + carry + extra + rng.logistic(size=(n, 2))
        if cell in ("D1", "D3"):
            carry = signal.mean(axis=1, keepdims=True) * np.array([.15, .30])
        else:
            carry = d * (x[:, t][:, [2, 4]] - 1)
    frame = pd.DataFrame(x.reshape(-1, 6), columns=row.F)
    frame["id"] = np.repeat(who, 3)
    frame["day"] = np.repeat(day, 3)
    frame["interaction"] = 1
    for k in bind.PARTNERS + bind.FEELINGS:
        frame[k] = 1
    for j, k in enumerate(FEEL):
        frame[k] = levels(h[:, :, j].ravel(), p[6 + j])
    return frame


def frame_hash(f):
    sha = hashlib.sha256(json.dumps(list(f.columns)).encode())
    for v in f.columns:
        sha.update(f[v].to_numpy(dtype="<i8").tobytes())
    return sha.hexdigest()


def check_frame(frame, cell):
    """Check per-place feature shares as well as all-report marginals."""
    p = targets(cell)
    errors = {}
    for j, name in enumerate([*row.F, *FEEL]):
        v = frame[name].to_numpy()
        pieces = [v] + ([v[t::3] for t in range(3)] if j < 6 else [])
        errors[name] = max(float(abs(np.bincount(a, minlength=7)[1:] / len(a) - p[j]).max())
                           for a in pieces)
    fixed = [k for k in bind.FEELINGS + bind.PARTNERS + ["interaction"] if k not in FEEL]
    if max(errors.values()) > .005 or not frame[fixed].eq(1).all().all():
        raise ValueError("Diary shares or constant fields failed")
    if frame.id.nunique() != PEOPLE or not frame.groupby(["id", "day"]).size().eq(3).all():
        raise ValueError("Wrong report clock")
    return errors
