"""Observed rows, truth, and excluded source-equivalence checks for V32."""
import json
import zlib
from functools import lru_cache

import numpy as np

from ..v31 import d_carry, d_diary
from ..v31.common import rng as maker_rng


def seed(*parts):
    data = json.dumps(["V32", *parts], sort_keys=True, separators=(",", ":"))
    return zlib.crc32(data.encode())


def cells():
    counts = (14, 30, 56, 120)
    xa = [dict(family="XA", days=t, floor=f, shared_sd=s)
          for f in ("none", "third", "two-thirds") for s in (0.0, 0.5) for t in counts]
    xb = [dict(family="XB", days=t) for t in counts]
    return xa + xb + [dict(cell, family="XC") for cell in xa]


def identity(cell):
    parts = [cell["family"], str(cell["days"])]
    if "floor" in cell:
        parts.extend([cell["floor"], str(cell["shared_sd"])])
    return "_".join(parts)


def diary_setting(n, days):
    return dict(people=n, days=days, prompts=1, worlds=1, population="TWO0",
                level_tied=False, rate_tied=False, event_rate=0.4, graded=False,
                floor="none", heavy_offset=0.0)


def latent_rows(s, lane, sd):
    """Follow V31's random draws in order, retaining the pre-rounding items."""
    g = maker_rng("D", s, lane, 0)
    n, t = s["people"], s["days"]
    react = d_diary.population(g, n, s["population"])
    usual = g.normal(0.6, 0.5, (n, 1))
    prob = np.clip(g.beta(4, 6, n) * s["event_rate"] / 0.4, 0.05, 0.95)
    x = (g.random((n, t)) < prob[:, None]).astype(float)
    shared = g.normal(0, sd, (n, t, 1))
    y = usual[:, None, :] + react[:, None, :] * x[:, :, None] + shared
    items = y[:, :, :, None] + g.normal(0, 0.8, (n, t, 2, 3))
    return usual[:, 0], react, x, items


@lru_cache(maxsize=2)
def offsets(sd):
    # A three-item mean is zero exactly when its largest item rounds to zero.
    s = diary_setting(65536, 1)
    _, _, _, items = latent_rows(s, "V32-excluded-floor-calibration", sd)
    edge = items.max(axis=-1) - 0.5
    return dict(zip(("third", "two-thirds"), np.quantile(edge, (1/3, 2/3))))


def observe(x, responses, labels):
    columns = x[:, :, None] * (labels[:, :, None] == np.arange(2))
    if responses.ndim == 3:
        y = np.take_along_axis(responses, labels[:, :, None], axis=2)[:, :, 0]
    else:
        y = responses
    return columns, y


def world(cell, w, lane):
    t = cell["days"]
    key = ["V32", lane, cell, w]
    labels = np.random.default_rng(seed(key, "labels")).integers(0, 2, (300, t))
    if cell["family"] == "XA":
        usual, react, x, items = latent_rows(diary_setting(300, t), key, cell["shared_sd"])
        if cell["floor"] != "none":
            offset = offsets(cell["shared_sd"])[cell["floor"]]
            items = np.clip(np.rint(items - offset), 0, 4)
        X, y = observe(x, items.mean(axis=3), labels)
        dial = react.sum(axis=1)
        truth = np.column_stack((usual, dial, react[:, 0] / dial))
        return dict(x=X, y=y, truth=truth, labels=labels.astype(np.uint8))
    records, truths = [], []
    for kind in ("EXPOSED", "REACTIVE"):
        s = dict(kind=kind, people=150, steps=t, gap=60, view="INTENSITY", worlds=1)
        generated = d_carry.generate(s, key)
        records.append(generated["records"][0])
        truths.append(generated["truth"][0])
    records = np.concatenate(records)
    X, y = observe(records[:, :, 0], records[:, :, 1], labels)
    return dict(x=X, y=y, truth=np.concatenate(truths),
                kind=np.repeat([0, 1], 150), labels=labels.astype(np.uint8))


def source_controls():
    errors = {}
    for floor in ("none", "mild", "heavy"):
        for days in (14, 30, 56, 120):
            s = dict(diary_setting(80, days), floor=floor, heavy_offset=1.2)
            lane = "V32-excluded-source-parity"
            raw = d_diary.generate(s, lane)
            _, react, x, items = latent_rows(s, lane, 0.5)
            if floor != "none":
                items = np.clip(np.rint(items - (1.2 if floor == "heavy" else 0)), 0, 4)
            ys = items.mean(axis=3)
            stats = np.stack([d_diary.statistics(x[:, h::2], ys[:, h::2]) for h in (0, 1)])
            errors[f"{floor}-{days}"] = max(float(np.max(abs(stats - raw["stats"][0]))),
                                            float(np.max(abs(react - raw["truth"][0]))))
    # A second, disjoint panel tests both noise levels and both target floors.
    floors = {}
    for sd in (0.0, 0.5):
        _, _, _, items = latent_rows(diary_setting(32768, 1), "V32-excluded-floor-check", sd)
        for name, target in (("third", 1/3), ("two-thirds", 2/3)):
            y = np.clip(np.rint(items - offsets(sd)[name]), 0, 4).mean(axis=-1)
            floors[f"{name}-{sd}"] = float((y == 0).mean())
            if abs(floors[f"{name}-{sd}"] - target) > 0.015:
                raise ValueError("Excluded rating-floor calibration failed")
    if max(errors.values()) > 1e-10:
        raise ValueError("V31 half-statistics/true reactivities disagree")
    x = np.array([[1., 1., 0., 1.]])
    response = np.array([[[1., 10.], [2., 20.], [3., 30.], [4., 40.]]])
    columns, y = observe(x, response, np.array([[0, 1, 0, 1]]))
    if not (np.array_equal(columns.sum(2), x) and np.array_equal(y, [[1, 20, 3, 40]])):
        raise ValueError("Observed event/response mismatch")
    return dict(source_max_errors=errors, excluded_floor_fractions=floors)
