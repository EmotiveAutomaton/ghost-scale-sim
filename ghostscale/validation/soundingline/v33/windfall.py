"""Two paired windfalls on the histories already verified in B."""
from dataclasses import replace
from hashlib import sha256
import json
import math

import numpy as np

from .agents import NEEDS, after_event, choose, report_rule
from .experiment import HISTORIES, PAIRS, SAMPLE_LIMIT, TOL, uniforms


def windfall(s, target):
    levels = list(s.levels)
    if target == "other":
        levels[1-s.hit] = 4
    elif target == "restore":
        levels[s.hit] = s.reference
    else:
        raise ValueError(target)
    return replace(s, levels=tuple(levels))


def closed_form(matching, event, hit, agent, bonus, target):
    # After restoration all five gaps equal one. Otherwise only the untouched
    # three and the original loss contribute to the squared gap.
    if target == "restore":
        total = 5 if matching == "equal" else 5.875
    elif matching == "equal":
        total = 12
    else:
        total = 19 if hit == 0 else 19.875
    gamma = 4 * math.exp(-total/20) if agent == "a" else 4
    push = call = math.exp(-0.2*gamma)
    if target == "other" and agent in ("c", "d1", "d2"):
        if event == "R":
            push *= math.exp(bonus)
        else:
            call *= math.exp(bonus/2 if agent == "d2" and hit == 0 else bonus)
    return total, [p/(1+push+call) for p in (push, call, 1.)]


def controls():
    checks = {}
    for event, hit in HISTORIES:
        s = after_event("unequal", event, hit)
        other, restored = (windfall(s, k) for k in ("other","restore"))
        checks[f"other_{event}_{hit}"] = other.levels[1-hit] == 4 and other.levels[hit] == s.levels[hit]
        checks[f"restored_{event}_{hit}"] = restored.levels == (3, 3, 3, 3, 3)
        for agent in ("c","d1","d2"):
            _, open_state = choose(other, "obstacle", agent, 1.5)
            _, closed = choose(restored, "obstacle", agent, 1.5)
            checks[f"closure_{event}_{hit}_{agent}"] = bool(open_state["channel"]) and not closed["carried"]
    if not all(checks.values()):
        raise ArithmeticError(str(checks))
    return checks


def run_c(parent, phase):
    receipt = json.loads((parent/"VERIFIED.json").read_bytes())
    data = (parent/(phase+".json")).read_bytes()
    if (not receipt["verified"] or receipt["replay"]["original"] != receipt["replay"]["replay"]
            or sha256(data).hexdigest() != receipt["replay"][phase]["summary"]):
        raise ValueError("Family B verification mismatch")
    source = json.loads(data)
    rows, traces = [], {}
    for row in source["rows"]:
        if row["menu"] != "obstacle":
            continue
        matching, agent, bonus = row["matching"], row["agent"], row["bonus"]
        for target in ("other","restore"):
            key = row["key"]+"-"+target
            histories, samples = [], []
            for before, (event, hit) in zip(row["histories"], HISTORIES, strict=True):
                if (before["event"], before["need"]) != (event, NEEDS[hit]):
                    raise ValueError("History order changed")
                s = windfall(after_event(matching, event, hit), target)
                p, state = choose(s, "obstacle", agent, bonus)
                burden, exact = closed_form(matching, event, hit, agent, bonus, target)
                if burden != s.burden(s.levels):
                    raise ArithmeticError("Incorrect windfall score")
                seeds, panel = uniforms("study", "obstacle", matching, event, hit, 20)
                if seeds != source["seeds"][f"obstacle-{matching}-{event}-{hit}"]:
                    raise ValueError("Unpaired windfall stream")
                actions = np.searchsorted(p.cumsum()[:2], panel[:, :, 0]).astype(np.uint8)
                samples.append(actions)
                counts = np.stack([(actions == i).sum(1) for i in range(3)], axis=1)
                histories.append(dict(event=event, need=NEEDS[hit], levels=s.levels, state=state,
                                      burden=burden, shortfall=s.shortfall, report=report_rule(s, agent),
                                      before_burden=before["burden"], before_shortfall=before["shortfall"],
                                      before_exact=before["exact"], before_sample=before["simulated"],
                                      library=p, exact=exact, simulated=counts.mean(0)/PAIRS,
                                      world_counts=counts, change=p-before["library"]))
            traces[key] = np.stack(samples)
            rows.append(dict(key=key, matching=matching, agent=agent, bonus=bonus,
                             target=target, histories=histories))
    return dict(rows=rows, parent_sha256=sha256(data).hexdigest()), traces


def validate_c(result, traces):
    rows = {row["key"]: row for row in result["rows"]}
    if len(rows) != 96 or set(rows) != set(traces):
        raise ValueError("Incomplete windfall grid")
    errors, sampling, null = [], [], []
    for key, row in rows.items():
        for h in row["histories"]:
            errors.append(max(abs(h["library"] - h["exact"])))
            sampling.append(max(abs(h["simulated"] - h["exact"])))
        if row["agent"] in ("c","d1","d2") and row["bonus"] == 0:
            plain = f"obstacle-{row['matching']}-0.0-o-{row['target']}"
            for h, o in zip(row["histories"], rows[plain]["histories"], strict=True):
                null.append(max(abs(h["library"] - o["library"])))
            if not np.array_equal(traces[key], traces[plain]):
                raise ArithmeticError("Zero-bonus actions differ")
    if not np.isfinite(errors+sampling+null).all() or max(errors+null) > TOL or max(sampling) > SAMPLE_LIMIT:
        raise ArithmeticError("C reconstruction or zero-bonus failure")
    return dict(policy_error=max(errors), frequency_error=max(sampling), zero_error=max(null),
                zero_cells=len(null), policy_cells=len(errors), tolerance=TOL, sample_limit=SAMPLE_LIMIT)
