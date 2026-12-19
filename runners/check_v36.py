"""Independent remeasurement from primitive evidence. No fitted scorer imports."""
import argparse
import itertools
import math
from pathlib import Path

from ghostscale.validation.soundingline.v36.protocol import PANELS, TRANSFERS, read, sha, digest, encode


def exact(record):
    import numpy as np
    from scipy.optimize import minimize
    def near(a, b, tol=1e-10):
        np.testing.assert_allclose(a, b, rtol=0, atol=tol)
    q = [.5, .65, .9]
    gains = []
    for reliability in q:
        error = min(sum((reliability if y == z else 1-reliability)*.5
                        for y, z in itertools.product((0, 1), repeat=2) if rule[z] != y)
                    for rule in itertools.product((0, 1), repeat=2))
        gains.append(.45 - error)
    near(record["REVISION_1"], gains)
    near(record["saving"], [.12-.01, 0])
    near(record["G"], [[1-.8, .8], [.5, .5]])
    near(record["HI"], [max((a == 0)+(a == 1) for a in [0, 1])/2, 1])
    a = np.array([2., 1., -1.])
    u = np.array([.7, -.6, .4])
    result = minimize(lambda x: np.sum((x-u)**2), u, jac=lambda x: 2*(x-u),
                      constraints={"type": "eq", "fun": lambda x: x@a-.2, "jac":lambda x:a},
                      method="SLSQP", options={"ftol":1e-14})
    assert result.success
    near(record["pin"], result.x)
    base = np.array([[2.4,-.4,0,0,0],[0,2.4,.8,-.4,0],[0,0,0,0,-1.6],[.4,.4,1.8,1.2,0]])
    points = np.random.default_rng(20261219).dirichlet([.18]*4, 4000) @ base
    ids = [np.linalg.norm(points,axis=1).argmax()]
    for _ in range(3):
        ids.append(np.min([np.linalg.norm(points-p,axis=1) for p in points[ids]],axis=0).argmax())
    best = np.full(len(points), np.inf)
    # Independent affine coordinates by least squares relative to a face origin.
    for r in range(1, 5):
        for face in itertools.combinations(ids, r):
            origin = points[face[0]]
            x = points-origin
            basis = (points[list(face[1:])]-origin).T
            w = np.linalg.lstsq(basis, x.T, rcond=None)[0]
            ok = (w >= -1e-12).all(0) & (w.sum(0) <= 1+1e-12)
            best[ok] = np.minimum(best[ok], ((x[ok] - w.T[ok]@basis.T)**2).sum(1))
    near(record["geometry"]["face"], best.mean())
    near(record["geometry"]["nearest"], .64964749, 1e-7)
    near(record["geometry"]["original"], [1.89268158,.89372531,.65854884,.00178762],1e-7)
    assert record["geometry"]["affine"][2] < 1e-20
    return {"independent":True, "face":float(best.mean()), "revision":gains}


def reconstruct(payload):
    _, count, n = PANELS[payload["stage"]]
    expected = [(t, i) for t in TRANSFERS for i in range(count)]
    if [(r["transfer"], r["block"]) for r in payload["rows"]] != expected:
        raise ValueError("incomplete or repeated block")
    for row in payload["rows"]:
        trace = row["trace"]
        if row["n"] != n or set(trace) != set(row["means"]) or not {"candidate","rival"} <= set(trace):
            raise ValueError("malformed evidence")
        for k, values in trace.items():
            if len(values) != n or not math.isclose(math.fsum(values)/n,row["means"][k],abs_tol=1e-10,rel_tol=1e-12):
                raise ValueError("reconstruction failure " + k)
    if digest(encode(payload["model"])) != payload["model_sha"]:
        raise ValueError("fit binding")
    return len(expected)*n


def verify_files(root, expected):
    a, b = (root/k/"payload.json" for k in ("fit","replay"))
    if sha(a) != sha(b):
        raise ValueError("nonidentical replay")
    payload = read(a)
    if payload["identity"] != expected:
        raise ValueError("stale scientific receipt")
    return dict(sha256=sha(a), model_sha=payload["model_sha"], n=reconstruct(payload),
                identical=True, identity=expected)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--verified",action="store_true",required=True)
    p.parse_args()
    from runners.run_v36 import verified, paths
    home, bulk = paths()
    n = total = 0
    for row in verified(home, bulk, deep=True):
        n += 1
        total += row["n"]
    print(f"{n} verified shards, {total} paired evaluations including excluded pilots")


if __name__ == "__main__":
    main()
