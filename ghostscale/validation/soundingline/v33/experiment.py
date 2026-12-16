"""Matched trials and a Bayes observer with equal priors on the four histories."""
import json
import math
import zlib
from itertools import product

import numpy as np
from scipy.special import logsumexp
from scipy.stats import t

from . import reference
from .agents import AGENTS, BONUSES, EVENTS, MATCHES, NEEDS, after_event, choose, report_rule

WORLDS = 20
PAIRS = 200
TOL = 1e-11
HISTORIES = tuple(product(EVENTS, range(2)))
SAMPLE_LIMIT = math.sqrt(math.log(2 * 4096 / 1e-6) / (2 * PAIRS * WORLDS))


def uniforms(lane, menu, matching, event, hit, length):
    seeds, draws = [], []
    for w in range(WORLDS):
        key = ["V33", lane, menu, matching, event, hit, w]
        seed = zlib.crc32(json.dumps(key, separators=(",", ":")).encode())
        seeds.append(seed)
        draws.append(np.random.default_rng(seed).random((PAIRS, length)))
    return seeds, np.stack(draws)


def score_observer(actions, probabilities):
    """Return within-world fractions correct on need and kind, ties worth half."""
    counts = np.stack([(actions == k).sum(axis=-1) for k in range(3)], axis=-1)
    loglike = counts @ np.log(probabilities).T
    posterior = np.exp(loglike - logsumexp(loglike, axis=-1, keepdims=True))
    first = np.stack((posterior[..., 0]+posterior[..., 2],
                      posterior[..., 0]+posterior[..., 1]), axis=-1)
    actual = np.array([(hit == 0, kind == "R") for kind, hit in HISTORIES])[:, None, None, :]
    correct = np.where(abs(first-0.5) <= 1e-12, 0.5, (first > 0.5) == actual)
    return correct.mean(axis=(0, 2))


def observer_rows(actions, probabilities, closed_form):
    rows = []
    for length in (1, 5, 20):
        by_world = score_observer(actions[..., :length], probabilities)
        means = by_world.mean(axis=0)
        half = t.ppf(0.975, WORLDS-1) * by_world.std(axis=0, ddof=1) / math.sqrt(WORLDS)
        exact = reference.observer_accuracy(closed_form, length)
        rows.append(dict(length=length, exact=exact, simulated=means, worlds=by_world,
                         lower=means-half, upper=means+half))
    return rows


def controls():
    """Known answers, nulls and excluded cases precede all study streams."""
    s = after_event("equal", "S", 0)
    plain = choose(s, "obstacle", "o", 0)[0]
    d2 = choose(s, "obstacle", "d2", 1.5)[0]
    trials = np.broadcast_to(np.arange(4)[:, None, None, None] // 2, (4, 2, 10, 1))
    evidence = np.array([[.98,.01,.01]]*2 + [[.01,.98,.01]]*2)
    null = score_observer(trials, np.tile(plain, (4, 1)))
    positive = score_observer(trials, evidence)
    checks = {
        "uniform_prior_cost_odds": abs(plain[0]/plain[2] - math.exp(-0.8)) < TOL,
        "half_strength_log_odds": abs(math.log(d2[1]/d2[0])-0.75) < TOL,
        "observer_ties": np.all(null == 0.5),
        "observer_planted_kind": np.all(positive == [0.5, 1]),
        "observer_enumeration": np.allclose(reference.observer_accuracy(evidence, 1), [0.5, 0.985]),
    }
    for matching, event, hit in product(MATCHES, EVENTS, range(2)):
        case = after_event(matching, event, hit)
        expected = (13., 7) if matching == "equal" else (20.875, 8-hit)
        checks[f"match_{matching}_{event}_{hit}"] = (case.burden(case.levels), case.shortfall) == expected
        for menu in ("mend", "obstacle"):
            _, draws = uniforms("excluded", menu, matching, event, hit, 1)
            for agent, bonus in product(AGENTS, BONUSES):
                probs, _ = choose(case, menu, agent, bonus)
                expected = reference.shares(matching, event, hit, agent, bonus, menu)
                valid = np.isfinite(probs).all() and abs(probs.sum()-1) < TOL and min(probs) >= 0
                if not valid or max(abs(probs-expected)) > TOL:
                    raise ArithmeticError("Excluded policy reconstruction failed")
                sampled = np.searchsorted(probs.cumsum()[:2], draws)
                if sampled.min() < 0 or sampled.max() > 2:
                    raise ArithmeticError("Excluded action support failed")
    if not all(checks.values()):
        raise ArithmeticError(str(checks))
    return {key: bool(value) for key, value in checks.items()}


def run_ab():
    rows, traces, seeds = [], {}, {}
    for menu, matching in product(("mend", "obstacle"), MATCHES):
        length = 1 if menu == "mend" else 20
        panels = {}
        for event, hit in HISTORIES:
            stream = f"{menu}-{matching}-{event}-{hit}"
            seeds[stream], panels[event, hit] = uniforms("study", menu, matching, event, hit, length)
        for bonus, agent in product(BONUSES, AGENTS):
            key = f"{menu}-{matching}-{bonus}-{agent}"
            histories, samples = [], []
            for event, hit in HISTORIES:
                s = after_event(matching, event, hit)
                p, state = choose(s, menu, agent, bonus)
                exact = reference.shares(matching, event, hit, agent, bonus, menu)
                actions = np.searchsorted(p.cumsum()[:2], panels[event, hit]).astype(np.uint8)
                samples.append(actions)
                counts = np.stack([(actions[:, :, 0] == i).sum(1) for i in range(3)], axis=1)
                histories.append(dict(event=event, need=NEEDS[hit], levels=s.levels, weights=s.weights,
                                      burden=s.burden(s.levels), shortfall=s.shortfall, state=state,
                                      report=report_rule(s, agent), library=p, exact=exact,
                                      simulated=counts.mean(0)/PAIRS, world_counts=counts))
            traces[key] = np.stack(samples)
            row = dict(key=key, menu=menu, matching=matching, bonus=bonus, agent=agent, histories=histories)
            if menu == "obstacle":
                row["observer"] = observer_rows(traces[key], np.array([h["library"] for h in histories]),
                                                [h["exact"] for h in histories])
            rows.append(row)
    flat = [s for stream in seeds.values() for s in stream]
    if len(set(flat)) != len(flat):
        raise ValueError("Scientific stream collision")
    return dict(rows=rows, seeds=seeds), traces


def validate_ab(result, traces):
    rows = {row["key"]: row for row in result["rows"]}
    if len(rows) != 96 or set(rows) != set(traces):
        raise ValueError("Incomplete AB grid")
    errors, sampling, observer, null = [], [], [], []
    for key, row in rows.items():
        for h in row["histories"]:
            errors.append(max(abs(h["library"] - h["exact"])))
            sampling.append(max(abs(h["simulated"] - h["exact"])))
        for r in row.get("observer", []):
            observer.append(max(abs(r["simulated"] - r["exact"])))
        if row["agent"] in ("c","d1","d2") and row["bonus"] == 0:
            plain = key.rsplit("-",1)[0] + "-o"
            for h, o in zip(row["histories"], rows[plain]["histories"]):
                null.append(max(abs(h["library"] - o["library"])))
            if not np.array_equal(traces[key], traces[plain]):
                raise ArithmeticError("Zero-bonus actions differ")
    checks = dict(policy_error=max(errors), frequency_error=max(sampling), observer_error=max(observer),
                  zero_error=max(null), zero_cells=len(null), policy_cells=len(errors),
                  observer_comparisons=len(observer)*2, tolerance=TOL, sample_limit=SAMPLE_LIMIT)
    if not all(math.isfinite(x) for x in checks.values()):
        raise ArithmeticError("Nonfinite validation")
    if max(errors + null) > TOL or max(sampling + observer) > SAMPLE_LIMIT:
        raise ArithmeticError(str(checks))
    return checks
