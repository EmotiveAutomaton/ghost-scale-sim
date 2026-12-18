"""E. Matched trials over four upbringing lengths and forty fresh events."""
import numpy as np
from .core import AGENTS, BONUS, N, choose, ci, empty_checks, random, stat, track, verify
from .learn import childhood_inputs, control_tables, histories, learner, policies, update

LENGTHS = (0, 5, 20, 80)
AT = (1, 5, 10, 20, 40)


def run():
    empty_checks()
    control_tables()
    up = childhood_inputs("E", 80)
    needs = (random("E", "need", 200, 40) >= .5).astype(int)
    uniforms = random("E", "acts", 200, 40)
    rows, verdicts = [], {k: [] for k in ("E1", "E2", "E3")}
    nearest = []
    for bonus in BONUS:
        for agent in AGENTS:
            initial = histories(agent, bonus, up, LENGTHS)
            bank, exact, base = policies(agent, bonus)
            for u in LENGTHS:
                for k in (0, 1):
                    table = None if initial[u] is None else initial[u].copy()
                    cost = np.zeros(N)
                    points, leans = {}, {}
                    for j in range(1, 41):
                        p = bank[k, needs[:, j-1]] if table is None else learner(agent, bonus, table, k, base)
                        a = choose(p, uniforms[:, j-1])
                        if u == 0 and j == 1 and table is not None:
                            verify("first_" + agent, p, exact[k, 0])
                            verify("sample_empty_" + agent, a, choose(exact[k, 0], uniforms[:, 0]))
                        track(a)
                        cost += .2*(a != 2)
                        if j in AT:
                            freq = (a.reshape(20, 200, 1) == np.arange(3)).mean(axis=1)
                            delta = freq[:, k]-freq[:, 1-k]
                            leans[j] = delta
                            fixed = table is None or (u == 0 and j == 1)
                            ref = exact[k].mean(axis=0) if fixed else None
                            if fixed:
                                verify("sampling", freq.mean(axis=0), ref, .054)
                            points[j] = dict(shares=stat(freq, ref),
                                             lean=stat(delta, ref[k]-ref[1-k] if fixed else None))
                        update(agent, table, k, a)
                    pay = stat(cost.reshape(20, 200).mean(axis=1),
                               8 * (1-exact[k, :, 2].mean()) if table is None else None)
                    start = points[1]["lean"]
                    change = ci(leans[40]-leans[1])
                    half = ci(leans[40] - .5*leans[1])
                    rows.append(dict(agent=agent, bonus=bonus, U=u, arm="RS"[k], at=points,
                                     total_cost=pay, change_ci=change, half_ci=half))
                    if u == 0:
                        value = start["exact"]
                        verdicts["E1"].append(value > 0 if agent in ("c", "e") else abs(value) < 1e-11)
                    if u == 80 and agent in ("f1", "f2"):
                        verdicts["E2"].append(start["mean"] > 0)
                    if agent in ("c", "e"):
                        verdicts["E3"].append(abs(start["exact"]-points[40]["lean"]["exact"]) < 1e-11)
                    if agent == "f2" and u == 80:
                        verdicts["E3"].append(leans[40].mean() < .5*leans[1].mean())
        for arm in "RS":
            matching = [z for z in rows if z["arm"] == arm and z["bonus"] == bonus]
            target = next(z["at"][1]["lean"]["exact"] for z in matching if z["agent"] == "c")
            candidates = [(abs(z["at"][1]["lean"]["mean"]-target), z["U"]) for z in matching if z["agent"] == "f1"]
            diff, u = min(candidates)
            nearest.append(dict(bonus=bonus, arm=arm, U=u, gap=diff))
    return dict(rows=rows, nearest=nearest, registrations={k: all(v) for k, v in verdicts.items()})
