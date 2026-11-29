"""Excluded design checks and one full-size cost fixture per count/family."""
import math
import time
from pathlib import Path

import numpy as np

from ..v23 import runtime
from ..v23.common import read, write, digest
from .study import fitted_points, question_points, scores, summarize, rank_score
from .worlds import source_controls


def compare(a, b):
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ArithmeticError("Summary fields differ")
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, list):
        if len(a) != len(b):
            raise ArithmeticError("Summary lengths differ")
        for x, y in zip(a, b):
            compare(x, y)
    elif isinstance(a, float):
        if not math.isclose(a, b, abs_tol=1e-11, rel_tol=1e-11):
            raise ArithmeticError(f"Summary differs: {a} vs {b}")
    elif a != b:
        raise ArithmeticError(f"Summary differs: {a} vs {b}")


def save_world(path, points):
    with path.open("xb") as f:
        np.savez_compressed(f, **points)
    return digest(path)


def probe(state):
    runtime.below_normal()
    state = Path(state)
    root = state / "excluded"
    root.mkdir(exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("The excluded fixture already has recorded output")
    checks = source_controls()
    a = np.arange(16.)
    for reference in (False, True):
        for expected, b in ((1., a), (-1., -a), (None, a*0)):
            result, n = rank_score(a, b, reference)
            compare(expected, result)
            assert n == 16
    write(root / "CONTROLS.json", checks)
    for t in (14, 30, 56, 120):
        xa = dict(family="XA", days=t, floor="two-thirds", shared_sd=0.5)
        for cell in (xa, dict(family="XB", days=t), dict(xa, family="XC")):
            start = time.process_time()
            family = cell["family"]
            target = root / f"{family}_{t}"
            target.mkdir()
            hashes = []
            for phase in ("original", "replay"):
                if family == "XC":
                    with np.load(root / f"XA_{t}" / (phase+".npz"), allow_pickle=False) as data:
                        p = question_points(cell, 0, "excluded", data)
                else:
                    p = fitted_points(cell, 0, "excluded")
                hashes.append(save_world(target / (phase+".npz"), p))
            if hashes[0] != hashes[1]:
                raise ArithmeticError("Excluded replay failed")
            with np.load(target / "original.npz", allow_pickle=False) as data:
                compare(summarize([scores(family, p)]), summarize([scores(family, data, True)], True))
            write(target / "RECEIPT.json", dict(sha256=hashes[0], cpu_seconds=time.process_time()-start))
    write(root / "COMPLETE.json", dict(cpu_seconds=time.process_time(), passed=True))
