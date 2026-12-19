"""The packet's planted geometry, exact controls and causal interface tests."""
import itertools
from fractions import Fraction
import numpy as np

from .protocol import check_trace, encode, digest


def geometry_fixture():
    rng = np.random.default_rng(20261219)
    C = np.array([[2.4,-.4,0,0,0], [0,2.4,.8,-.4,0],
                  [0,0,0,0,-1.6], [.4,.4,1.8,1.2,0.]])
    U = rng.dirichlet([.18]*4, size=4000) @ C
    _, _, vt = np.linalg.svd(U, full_matrices=False)
    error = lambda X: ((U-X)**2).sum(axis=1).mean()
    ids = [int((U*U).sum(1).argmax())]
    while len(ids) < 4:
        dist = ((U[:,None,:]-U[ids])**2).sum(2)
        ids.append(int(dist.min(1).argmax()))
    V = U[ids]
    W = np.full((len(U), 4), .25)
    for _ in range(60):
        W *= np.exp(-.15*((W@V-U)@V.T))
        W /= W.sum(1, keepdims=True)
    assert W.min() >= 0 and np.allclose(W.sum(1), 1)
    original = [error((U@vt[:d].T)@vt[:d]) for d in (1,2)]
    original += [error(V[W.argmax(1)]), error(W@V)]
    assert np.allclose(original, [1.89268158,.89372531,.65854884,.00178762],
                       rtol=0, atol=1e-7)
    nearest = ((U[:,None,:]-V)**2).sum(2).min(1).mean()
    sv = np.linalg.svd(U-U.mean(0), compute_uv=False)
    affine = np.array([(sv[d:]**2).sum()/len(U) for d in (1,2,3)])
    assert abs(nearest-.64964749) < 1e-7 and affine[2] < 1e-20
    # Solve on every nonempty face of this small affinely independent hull.
    best = np.full(len(U), np.inf)
    for k in range(1,5):
        for ix in itertools.combinations(range(4),k):
            T = V[list(ix)]
            M = np.block([[T@T.T, np.ones((k,1))],
                          [np.ones((1,k)), np.zeros((1,1))]])
            rhs = np.c_[U@T.T, np.ones(len(U))]
            weights = np.linalg.solve(M, rhs.T).T[:,:k]
            d2 = ((weights@T-U)**2).sum(1)
            best = np.minimum(best, np.where(weights.min(1)>=-1e-12,d2,np.inf))
    assert best.mean() < 1e-8 and best.mean() <= original[-1]
    return original, nearest, affine, best.mean()


def project(u, a, b, *, upper=False):
    u, a = np.asarray(u, float), np.asarray(a, float)
    if u.shape != a.shape or not np.isfinite([*u, *a, b]).all() or a @ a <= 0:
        raise ValueError("invalid relation")
    gap = a @ u - b
    return u - a * (max(0., gap) if upper else gap) / (a @ a)


def revise(prior, owner, request, allowed=True):
    if request not in (-1, 0, 1) or prior not in (-1, 0, 1):
        raise ValueError("invalid displacement")
    return request if allowed and owner == "writer" else prior


def forecast(visible):
    if visible not in ("warmer refusal", "refuse warmly"):
        raise ValueError("unknown request")
    return .5


def revision(q):
    if not .5 <= q <= 1:
        raise ValueError("cue reliability")
    q = Fraction(str(q))
    return float(Fraction(1, 2) - Fraction(1, 20) - sum(
        min((q if y == z else 1-q)/2 for y in (0, 1)) for z in (0, 1)))


def routes(q):
    mass = [(y, z, (q if y == z else 1-q)/2) for y in (0, 1) for z in (0, 1)]
    return [sum(p for y, z, p in mass if y == (z ^ flip)) for flip in (1, 0)]


def twins():
    x = np.array([[1., -1.], [-1., 1.]])
    history = np.sum(x*x, axis=1)
    assert history[0] == history[1]
    probe = np.sum((x - [.5, 0])**2, axis=1)
    return [float(np.mean(history == 0) + .5), float(np.mean((probe > 2) == [0, 1]))]


def controls():
    original, nearest, affine, face = geometry_fixture()
    u, a, b = np.array([.7, -.6, .4]), np.array([2., 1., -1.]), .2
    v = project(u, a, b)
    assert abs(v @ a - b) < 1e-12 and np.allclose(project(v, a, b), v)
    assert np.array_equal(project(u, a, 10, upper=True), u)
    evidence = [(wording, future) for wording in ("warmer refusal", "refuse warmly")
                for future in (0, 1)]
    assert all(forecast(wording) == .5 for wording, _ in evidence)
    assert revise(-1, "outside", 1) == -1 and revise(-1, "writer", 1) == 1
    assert revise(0, "writer", 1, False) == 0 and revise(1, "writer", 0) == 0
    assert revise(revise(-1, "writer", 1), "writer", -1) == -1
    for bad in (lambda: project(u, a*0, b), lambda: revision(1.2),
                lambda: revise(0, "writer", 2),
                lambda: check_trace({"candidate": [1.], "rival": [np.nan]}, 1)):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("corruption accepted")
    out = dict(geometry=dict(original=original, nearest=nearest, affine=affine, face=face),
               saving=[(1-.01)-(1-.12), (1-.12)-(1-.12)], pin=v,
               REVISION_1=[revision(q) for q in (.50, .65, .90)],
               G=[routes(.8), routes(.5)], HI=twins(),
               duplicates=[0, 0, 0, 1, 1], override="blocked", undo=True)
    return out
