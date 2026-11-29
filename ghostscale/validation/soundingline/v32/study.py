"""Apply the supplied fits, retain person-level points and reconstruct summaries."""
import math
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata, spearmanr

from .worlds import seed, world

ROOT = Path(__file__).resolve().parents[4]
PREFLIGHT = ROOT / "docs/versions/v32-the-wrong-model/preflight"
sys.path.insert(0, str(PREFLIGHT / "ops"))
import op_person_slopes
import op_settings_inv
import op_settings_model

SETTINGS = ("base", "dial", "share_0")
ANSWERS = ((0.4, False), (0.6, False), (0.8, False), (0.6, True))


def fitted_points(cell, w, lane):
    points = world(cell, w, lane)
    x, y = points["x"], points["y"]
    n, t = y.shape
    person = np.repeat(np.arange(n), t)
    half = np.tile(np.arange(t) % 2, n)
    fit_seed = seed(cell, w, lane, "operators")
    # Supplied slope comparator uses the carried design (group rates 0.6, 0.4).
    carry = np.stack([op_settings_model.carry(person_x, 0.6, 0.4) for person_x in x])
    slopes = op_person_slopes.run(y.ravel(), carry.reshape(-1, 2), person, half, B=200, seed=fit_seed)
    p = slopes["people"]
    fitted = np.full((n, 3), np.nan)
    if p["ids"]:
        fitted[p["ids"]] = np.column_stack((p["level_pooled"], p["dial_pooled"], p["share_pooled"][0]))
    inv = op_settings_inv.run(y.ravel(), x.reshape(-1, 2), person, half=half,
                              M=1000, B=200, seed=fit_seed)
    if inv["person_ids"] != list(range(n)):
        raise ValueError("Inverted fit lost person identity")
    post = inv["per_person"]
    return dict(points, slopes=fitted,
                inverted=np.column_stack([post[k]["mean"] for k in SETTINGS]),
                sd=np.column_stack([post[k]["sd"] for k in SETTINGS]))


def answer_moments():
    # V31 TWO0 has independent log reactivities with variance 0.25.
    nodes, weights = np.polynomial.hermite.hermgauss(64)
    var_share = np.dot(weights, (expit(nodes) - 0.5) ** 2) / math.sqrt(math.pi)
    return (np.array([0.6, 2*np.exp(0.125), 0.5]),
            np.array([0.25, 2*np.exp(0.25)*np.expm1(0.25), var_share]))


def question_points(cell, w, lane, parent):
    truth, estimate, sd = (parent[k] for k in ("truth", "inverted", "sd"))
    if not np.isfinite(sd).all() or (sd <= 0).any():
        raise ValueError("Unusable posterior uncertainty")
    mean, var = answer_moments()
    noise = np.random.default_rng(seed(cell, w, lane, "answer")).standard_normal(truth.shape)
    answers, variances, combined = [], [], []
    for reliability, pulled in ANSWERS:
        variance = var * (1/reliability - 1)
        answer = truth + np.sqrt(variance) * noise
        if pulled:
            answer = (answer + mean) / 2
            variance = (var + variance) / 4  # Unconditional MSE around the true setting.
        weight = 1 / variance
        combined.append((answer * weight + estimate / sd**2) / (weight + 1/sd**2))
        answers.append(answer)
        variances.append(variance)
    return dict(truth=truth, inverted=estimate, sd=sd, answer=np.array(answers),
                answer_variance=np.array(variances), combined=np.array(combined))


def rank_score(a, b, reference=False):
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 4 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None, len(a)
    if reference:
        a = rankdata(a) - (len(a)+1)/2
        b = rankdata(b) - (len(b)+1)/2
        return float(np.dot(a, b) / np.sqrt(np.dot(a, a)*np.dot(b, b))), len(a)
    return float(spearmanr(a, b).statistic), len(a)


def scores(family, p, reference=False):
    rows = {}
    def add(key, a, b):
        rows[key] = rank_score(a, b, reference)
    if family == "XA":
        for method in ("slopes", "inverted"):
            for k, setting in enumerate(SETTINGS):
                add(f"{method}/{setting}", p["truth"][:, k], p[method][:, k])
    elif family == "XB":
        for group, mask in (("mixed", np.ones(len(p["kind"]), bool)),
                            ("exposed", p["kind"] == 0), ("reactive", p["kind"] == 1)):
            for method in ("slopes", "inverted"):
                for k, target in enumerate(("exposure", "reaction")):
                    add(f"{group}/{method}/{target}", p["truth"][mask, k], p[method][mask, 1])
    else:
        for j, (reliability, pulled) in enumerate(ANSWERS):
            combined = p["combined"][j]
            if reference:
                ratio = p["sd"]**2 / (p["sd"]**2 + p["answer_variance"][j])
                rebuilt = p["inverted"] + ratio * (p["answer"][j] - p["inverted"])
                if not np.allclose(combined, rebuilt, rtol=1e-11, atol=1e-11):
                    raise ValueError("Precision combination reconstruction differs")
                combined = rebuilt
            scenario = f"{reliability}" + ("-pulled" if pulled else "")
            for k, setting in enumerate(SETTINGS):
                for method, values in (("ask", p["answer"][j]), ("watch", p["inverted"]),
                                       ("combined", combined)):
                    add(f"{scenario}/{setting}/{method}", p["truth"][:, k], values[:, k])
    return rows


def summarize(world_scores, reference=False):
    result = {}
    for key in sorted(world_scores[0]):
        values = [w[key][0] for w in world_scores if w[key][0] is not None]
        counts = [w[key][1] for w in world_scores]
        average = math.fsum(values) / len(values) if values else None
        success = sum(v >= 0.7 for v in values)
        if not reference and values:
            average = float(np.mean(values))
        result[key] = dict(mean=average, worlds=len(world_scores), defined=len(values),
                           at_bar=success, fraction=success/len(world_scores),
                           people_range=[min(counts), max(counts)])
    return result
