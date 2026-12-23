"""This is a demonstration in a made world, not evidence about people."""
import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from ghostscale.validation.soundingline.v37 import c as modes
from ghostscale.validation.soundingline.v37.base import (
    CAVEAT, DOC, HOME, OUT, ROOT, PACKET, TRANSFERS, read, sha, save, encode, require, utc)
from runners import run_v37 as q
from runners.bind_v36 import validate_inventory
from runners.bind_v37_a import LEAF, VERSION
from runners.file_v37 import c_counts, c_table
from runners import file_v37_incidents as incidents
from runners import file_v37_controls as controls
from runners.file_v37_g import map_rows
from runners.tables_v37 import count

GROUPS = {"F": ("F",), "H_DIAGNOSIS": ("H",), "D_DIAGNOSIS": ("D",),
          "B": ("B", "B2"), "A4": ("A4",), "C_SPEED": ("Cfast", "Cslow"),
          "F_RENEW": ("Frenew",), "G_TWO": ("Gtwo",), "C_PRECISION": ("C100",),
          "E_REPAIR": ("Erepair",), "H_REPAIR": ("Hrepair",), "D_REPAIR": ("Drepair",),
          "H_48": ("H48",), "D3": ("D3",)}
BELOW = "No finding about people. The comparison depends on the specified generator."
PREFIX = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def evidence(unit, stage="audit"):
    if unit in controls.NAMES:
        return controls.stage(unit, stage)
    if stage == "audit":
        return OUT / (unit + "_FOLLOW_AUDIT.json")
    return OUT / "continuation" / unit / (stage + ".json")


def checked(unit):
    if unit in controls.NAMES:
        return controls.checked(unit)
    path = evidence(unit)
    proof = read(path)
    plan = read(OUT / "plans/CONTINUATION.json")
    # These three receipts predate the pending-Holm fix. Their verifier is in bf62ab43b9.
    verifier = ("25ced9cfd368e67971030f43d795ffcbccfc54a00250ed2d37f040b79a235e3f"
                if unit in ("F", "H", "D") else sha(ROOT / "runners/audit_v37_follow.py"))
    require(proof["registration"] == plan["identity"] and proof["unit"] == unit and
            proof["packet"] == PACKET and proof["verifier"] == verifier,
            "audit binding")
    roster = plan["plans"][unit]["stages"]
    require(set(roster) == set(proof["stages"]), "stage coverage")
    for stage, cert in proof["stages"].items():
        source = OUT / "continuation" / unit / (stage + ".json")
        obj = read(source)
        require(obj["parent"] == plan["identity"] and obj["packet"] == PACKET and
                obj["stage"] == stage and obj["unit"] == unit and sha(source) == cert["sha"] and
                obj["complete"] == cert["count"] == sum(n for c, n in roster[stage]) and
                obj["worker_cpu"] == cert["cpu"] and len(obj["receipts"]) == cert["chunks"] and
                obj["state"] == cert["state"] and
                (stage == "primary" or cert["state"] == "verified"), "stage receipt")
    return read(OUT / "continuation" / unit / "primary.json"), proof


def pair(x, j):
    return f"{x['estimate'][j]:.5f} [{x['interval'][0][j]:.5f}, {x['interval'][1][j]:.5f}]"


def text(x):
    if x is None:
        return "—"
    return f"{x:g}" if isinstance(x, (int, float)) else str(x)


def line(*values):
    return "|" + "|".join(text(v) for v in values) + "|"


def prices(x):
    require(x["gate"] and len(x["tables"]) == 7776 and len(x["threshold"]) == 1296, "F grid")
    no_regret = perfect = 0
    wins = [[0]*3 for _ in range(4)]
    by_fee = Counter()
    for c, t in x["tables"]:
        v = t["expected"]
        for j in range(3):
            for i in range(4):
                won = max(a[j] for a in v) - v[i][j] <= 1e-10
                require(won == t["winners"][i][j], "best answer")
                wins[i][j] += won
            by_fee[c["fee"], j] += v[3][j] > max(a[j] for a in v[:3]) + 1e-10
        if c["regret"] == 0:
            require(all(t["winners"][0]), "no regret")
            no_regret += 1
        elif c["push"] == 0 and c["accuracy"] == 1:
            require(all(v[2][j] > v[0][j] for j in (1, 2)), "perfect reading")
            perfect += 1
    for i, row in enumerate(x["threshold"]):
        group = x["tables"][6*i:6*i+6]
        for j, label in enumerate(("calm", "life"), 1):
            value = row["bounds"][label]
            hit = next(((c["accuracy"], t["expected"][0][0]-t["expected"][2][0])
                        for c, t in group if t["expected"][2][j] > t["expected"][0][j]+1e-10), None)
            require((hit is None and value is None) or
                    (hit is not None and value is not None and hit[0] == value["accuracy"]
                     and abs(hit[1]-value["vote_loss"]) < 1e-10), "break-even cell")
    require(all(counts == [by_fee[float(fee), j] for j in range(3)]
                for fee, counts in x["asking"].items()), "question prices")
    return wins, no_regret, perfect


def score_report(x, renew):
    wins, n, k = prices(x)
    counts = [sum(t["bounds"][s] is not None for t in x["threshold"]) for s in ("calm", "life")]
    if renew:
        prior = checked("F")[0]["outcome"]
        require(all(c == d and t["expected"] == u["expected"]
                    for (c, t), (d, u) in zip(x["tables"], prior["tables"], strict=True)) and
                prior["threshold"] == x["threshold"], "stress settlement")
        claim = "Renewing stress left all 7,776 exact score comparisons and all 1,296 break-even settings unchanged."
    else:
        claim = (f"Offering an alternative beat fulfilling the request at one or more tested reading accuracies "
                 f"in {counts[0]} of 1,296 settings on calm endorsement and {counts[1]} on lifetime utility.")
    lines = [claim, "", "## F1 and F2 · Best or tied by score", "",
             f"Doing the request won or tied in all {n} zero-regret settings. A perfectly read route "
             f"beat doing it on both delayed scores in all {k} positive-regret settings without push-back.",
             "", "| Answer | Vote | Calm | Life |", "|---|---:|---:|---:|"]
    lines += [line(name, *v) for name, v in zip(("Do", "Decline", "Route", "Ask"), wins)]
    lines += ["", "## F3 · When asking beats every direct answer", "",
              "Each fee covers 2,592 settings. A tie is excluded here.", "",
              "| Fee | Vote | Calm | Life |", "|---|---:|---:|---:|"]
    lines += [line(fee, *v) for fee, v in x["asking"].items()]
    lines += ["", "## What follows from the build", "",
              "Every bill settles by decision 60 without discounting. Delay alone cannot change the exact totals. "
              "The sampled lives use fresh draws. Their estimates can differ. The route can forfeit immediate votes "
              "at the first accuracy that pays later. The first two scores are per answer and the last per life.",
              "", "## First strict crossing and its immediate vote loss", "",
              "A dash means no crossing through perfect reading. The fee and half-life change neither direct "
              "answer's exact return. The table collapses only identical boundaries. The primary JSON retains "
              "every setting, exact winner, simulated estimate and interval.", ""]
    grid = {}
    for t in x["threshold"]:
        key = tuple(t["setting"][s] for s in ("regret", "loss", "share", "push"))
        require(grid.setdefault(key, t["bounds"]) == t["bounds"], "cannot collapse")
    require(len(grid) == 144, "route settings")
    lines += ["| Regret | Loss | Upfront share | Push | Calm | Vote loss | Life | Vote loss |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, bounds in grid.items():
        lines.append(line(*key, *((bounds[s] or {}).get(a)
                          for s in ("calm", "life") for a in ("accuracy", "vote_loss"))))
    return lines


def diagnoses(unit, x):
    require(not x["gate"], "diagnosis expected")
    if unit == "H":
        v, = [v for c, v in x["tables"] if c["world"] == "labels"]
        require(not v["passed"] and v["false_calls"] > 20, "H labels")
        return [f"Random labels produced {v['false_calls']} false differences in 200 panels. The limit was 20.",
                "", "All participants were truthful. The average scores under the two labels were "
                f"{v['mediating']:.5f} and {v['partisan']:.5f}. The panel interval for the mean difference was "
                f"[{v['limits'][0]:.5f}, {v['limits'][1]:.5f}]. That interval answers a different question "
                "from the within-panel false-call count.", "",
                "## What follows from the build", "",
                "The same pair contributes to both users' scores. The label test draws users within each group. "
                "Check sensitivity to this pairing before the one permitted repair with fresh pilots. "
                "No tipping share is licensed. H1 through H3 and the 48-user reserve remain held."]
    bad = [(r, j) for r, flags in x["none_excess"].items() for j, flag in enumerate(flags) if flag]
    require(bad == [("free", 1)], "none control")
    z = x["contrasts"]["none"]["free"]
    return [f"In the no-switch world the label-free reader saved {pair(z, 1)} nats per decision "
            "on changed roles. The allowed mean gain was at most .005.",
            "", "The graph estimate was " + pair(z, 0) + ". The no-switch check applies separately to both "
            "transfers. The apparent attended-world lead cannot settle the comparison.", "",
            "## What follows from the build", "",
            "The label-free reader reweights surprising past actions even when priority never switches. "
            "This can improve an ordinary frequency baseline. The control miss alone does not establish why. "
            "Check this baseline before the one permitted repair with fresh pilots. D1, D2, D3 and the "
            "joint Holm decision remain held. No callout threshold is released."]


def conflicts(first, second):
    require(first["rule"] and first.get("holm") is None, "B ruling")
    lines = ["At choice noise .25 both transfers first reached 160 correct selections in 200 agents "
             "at 16 trials for the one-layer generator and one trial for the two-stage generator.", "",
             "## B1 · Paired savings in nats per decision", "",
             "For each structured world a positive value favors its own model. On flat choices a positive "
             "value favors one layer. Intervals use paired draws of fits and blocks. The four structured "
             "comparisons clear .005 separately. The joint Holm decision still requires a qualified D1.", "",
             "| World | Graph | Roles |", "|---|---:|---:|"]
    for world in ("one", "two", "flat"):
        t = first["contrasts"][world]
        lines.append(line(world, pair(t, 0), pair(t, 1)))
    lines += ["", "## B2 · How much history was needed?", "",
              "Each triple gives one-layer selections, two-stage selections and exact ties out of 200. "
              "Flat has no correct label. Prefixes share the same agents.", "",
              line("World", "Transfer", "Noise", "First", *PREFIX), line(*(["---"]*13))]
    for c, v in second["tables"]:
        triples = list(zip(v["one"], v["two"], v["tied"], strict=True))
        require(len(triples) == len(PREFIX) and all(sum(z) == 200 for z in triples), "B2 coverage")
        w = c["world"]
        target = next((n for n, k in zip(PREFIX, v.get(w, [])) if k >= 160), None)
        require(target == v["first"], "trial boundary")
        if w != "flat" and c["noise"] == .25:
            require(target == (16 if w == "one" else 1), "B2 summary")
        lines.append(line(w, c["transfer"], c["noise"], target,
                          *("/".join(map(str, t)) for t in triples)))
    return lines + ["", "## What follows from the build", "",
                    "Both fits have one free inverse noise parameter. Flat choices use a different continuous "
                    "law. The direction of their error shows which approximation worked better here. "
                    "No flat trial supplies evidence for a true layer count."]

def priors(x):
    grid = x["table"]
    require([t["share"] for t in grid] == [0, .05, .1, .2, .4] and
            all(t["recovery"] == [None, None] for t in grid), "A4 recovery")
    lines = ["At every tested share of wide priors, neither transfer returned within .02 of its "
             "pre-change mean cost in a full eight-decision block during the next 64 decisions.", "",
             "The stable world and changed world have separate trajectories. Savings subtract the mixed "
             "population's cost from that of the all-tight population. A missing recovery time is right-censored.",
             "", "| Wide share | Transfer | Stable cost | Saving and 95% interval | Best post-change block excess |",
             "|---:|---|---:|---:|---:|"]
    for t in grid:
        for j, transfer in enumerate(TRANSFERS):
            v = t["after"][j]
            excess = min(sum(v[i:i+8])/8 for i in range(64, 128, 8))-sum(v[:64])/64
            require(excess > .02, "post-change block")
            lines.append(line(t["share"], transfer, t["still"][j], pair(t["saving"], j), excess))
    return lines + ["", "## What follows from the build", "",
                    "A wide prior has weight one and a tight prior eight. Both retain earlier observations. "
                    "The remaining lifetime bounds measurable recovery. These data cannot establish permanent failure."]


def speeds(fast, slow):
    lines = []
    numbers = []
    for part in (fast, slow):
        rows = part["tables"]
        require(len(rows) == 144 and all(v["n"] == 20 for v in rows), "C reserve")
        grid = {}
        positive = 0
        for t in rows:
            c, counts = t["cell"], t["counts"]
            key = (c["noise"], c["stride"], c["length"])
            hits = counts["modes"]["positive"]
            grid.setdefault(key, {})[c["world"]] = hits
            if c["world"] in ("own", "crowd"):
                positive += hits
        speed = rows[0]["cell"]["speed"]
        numbers.append(positive)
        lines += [f"## Restoration {speed} per step", "",
                  "Each column counts detections among 20 panels. See the linked primary tables for conditional "
                  "handover, entry entropy and fragile-stay means and their denominators.", "",
                  "| Noise | Spacing | Readings | Own | Crowd | Smooth | None |",
                  "|---:|---:|---:|---:|---:|---:|---:|"]
        for key, value in sorted(grid.items()):
            lines.append(line(*key, *(value[w] for w in ("own", "crowd", "smooth", "none"))))
        lines.append("")
    return [f"Across the 36 settings, the reader detected modes in {numbers[0]:,} of 1,440 planted panels "
            f"at restoration .5 and {numbers[1]:,} of 1,440 at restoration .05.", "",
            "## What follows from the build", "",
            "Restoration changes the duration of the planted mode. Slow restoration can also accumulate unmet "
            "needs. The difference cannot be attributed to duration alone. Smooth and empty rivals remain "
            "separate. These panels are independent of the original speed and the precision map.", "", *lines]


def precision(x):
    tables = x["tables"]
    totals = Counter()
    for t, spec in zip(tables, modes.grid(), strict=True):
        require(t["n"] == 100 and all(t["cell"][k] == v for k, v in spec.items()), "C precision grid")
        require(all(0 <= v["positive"] <= v["available"] <= 100 for v in t["counts"].values()),
                "C precision counts")
        v = c_counts(t)
        stride, world = spec["stride"], spec["world"]
        totals[stride, world] += v["detected"]
        if world in ("own", "crowd"):
            totals[stride, "planted"] += v["detected"]
            totals[stride, "eligible"] += v["eligible"]
            totals[stride, "called crowd"] += t["counts"]["crowd"]["positive"]
            totals[stride, world+" right"] += v["correct"] or 0
            totals[stride, world+" seen"] += v["eligible"]
    calls, details = c_table(tables)
    lines = [f"With readings 40 steps apart, the reader detected modes in {totals[40,'planted']:,} of "
             f"2,400 planted panels. It classified {totals[40,'called crowd']:,} of "
             f"{totals[40,'eligible']:,} eligible panels as crowd, including "
             f"{totals[40,'own seen']-totals[40,'own right']:,} from the own world.", "",
             "## Detection and classification by sampling interval", "",
             "Each row combines 12 settings with 100 fresh panels per world and setting. "
             "The first four counts give detections out of 1,200 per world. "
             "The final two columns give correct classifications among detections with a usable handover. "
             "A dash marks an empty denominator.", "",
             "| Every k steps | Own | Crowd | Smooth | None | Own right | Crowd right |",
             "|---:|---:|---:|---:|---:|---:|---:|"]
    for k in (1, 10, 40):
        right = [f"{totals[k,w+' right']}/{totals[k,w+' seen']}" if totals[k,w+" seen"] else "—"
                 for w in ("own", "crowd")]
        lines.append(line(k, *(totals[k,w] for w in modes.WORLDS), *right))
    return lines + ["", "## What follows from the build", "",
                    "An own mode ends when its cue falls below .1. A crowd mode can also end when other cues rise. "
                    "Sampling can skip the readings that distinguish these endings. The switching model can "
                    "therefore predict held-out sequences better even when the reader cannot tell the worlds apart.", "",
                    "This reserve repeats the [original map](C.md) at restoration .25 with the same model "
                    "orders, gain test and handover threshold. Its 14,400 panels exclude the 160 new pilots "
                    "and all earlier panels. The original reference gate stands. Neither recovery nor "
                    "classification has a pass mark.", "",
                    "## C2 and C3 by setting", "", *calls, "",
                    "## C3 features among detections", "",
                    "Each mean has its own support count in parentheses. A dash means no observations.",
                    "", *details]


def traits(x):
    grid = list(map_rows(x))
    require(len(grid) == 36 and all(t["cell"]["two"] for t in x["tables"]), "two traits")
    hits = sum(first is not None for days, r, model, term, first, controls, power in grid)
    lines = [f"With two traits correlated at .3, {hits} of 36 schedule, reliability, method and timing "
             "combinations reached four in five detections at one or more tested sizes.", "",
             "## What follows from the build", "",
             "Both measured traits enter the model. Each cell uses 40 panels for two-step slopes and the "
             "first 20 for the censored model. A first crossing is descriptive. Later cells may reverse. "
             "The none and level-only columns count calls with no planted moderation.", "",
             "| Days multiplier | Reliability | Fit | Timing | First | None | Level | .10 | .25 | .50 | 1 |",
             "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for days, r, model, term, first, control, power in grid:
        lines.append(line(days, r, model, term, first, *map(count, control+power)))
    return lines


def render(key, data):
    if key in ("H_REPAIR", "H_48"):
        return controls.bargaining(GROUPS[key][0], data[0])
    if key == "D_REPAIR":
        return controls.attention(data[0])
    if key == "D3":
        return controls.probes(data[0])
    if key.startswith("F"):
        return score_report(data[0], key == "F_RENEW")
    if key.endswith("DIAGNOSIS"):
        return diagnoses(key[0], data[0])
    return {"A4": priors, "C_SPEED": speeds, "G_TWO": traits, "B": conflicts,
            "C_PRECISION": precision, "E_REPAIR": incidents.report}[key](*data)


TITLES = {"F": "Votes, endorsement and lifetime utility", "F_RENEW": "Renewed stress",
          "H_DIAGNOSIS": "H label check", "D_DIAGNOSIS": "D no-switch check",
          "B": "Choice rules on conflict trials", "A4": "Wide priors after reversal",
          "C_SPEED": "Fast and slow restoration", "G_TWO": "Two correlated traits",
          "C_PRECISION": "Mode detection and ending rules at 100 panels per cell",
          "E_REPAIR": "Shorter replies and apparent fading after the single repair",
          "H_REPAIR": "Shared games and random labels", "H_48": "Bargaining with 48 users",
          "D_REPAIR": "Attention and earlier choices", "D3": "Callouts and held choices"}


def document(key):
    units = GROUPS[key]
    checks = [checked(u) for u in units]
    adverse = key.endswith("DIAGNOSIS")
    failed = key in ("E_REPAIR", "H_REPAIR", "D_REPAIR") and not checks[0][0]["outcome"]["gate"]
    state = "INSTRUMENT FAILED" if failed else ("diagnose" if adverse else "verified")
    require(all(obj["state"] == state for obj, proof in checks), "instrument disposition")
    table = render(key, [obj["outcome"] for obj, proof in checks])
    caption = state if failed else ("DIAGNOSIS PENDING REPAIR" if adverse else "DESCRIPTIVE ONLY")
    lines = [CAVEAT, "", "# " + TITLES[key], "", f"**{caption}.** " + table[0],
             *table[1:], "", "## Evidence and costs", "",
             "The archive check compared each original with its replay and reconstructed the cell summaries. "
             "All comparisons are conditional on the [registered continuation](CONTINUATION.md). "
             "The CPU column includes replay. Audit time is separate.", "",
             "| Evidence | Stage | Units | Worker CPU s | Overhead s | Audit CPU s |",
             "|---|---|---:|---:|---:|---:|"]
    for unit, (obj, proof) in zip(units, checks):
        for split in ("cut", "moments", "pilot", "screen", "primary"):
            if split not in proof["stages"]:
                continue
            v = proof["stages"][split]
            audit_link = evidence(unit).relative_to(ROOT).as_posix()
            source_link = evidence(unit, split).relative_to(ROOT).as_posix()
            lines.append(line(f"[{unit}](../../../{audit_link})",
                              f"[{split}](../../../{source_link})",
                              v["count"], *(f"{v[k]:.3f}" for k in ("cpu", "overhead_cpu", "verify_cpu"))))
    if key.startswith("F"):
        lines += ["", "The unit count for primary is settings. Each has 200 paired lives. "
                  "Each of the two excluded pilot settings has 40 lives."]
    if not adverse:
        lines += ["", "Only generated aggregates enter the [exchange inventory](../../exchange/NS1/G/dec21a/01-bind/INDEX.md)."]
    return ("\n".join(lines)+"\n").encode(), checks


def readings(unit, x, to=None):
    if unit in controls.NAMES:
        yield from controls.readings(unit, x, to)
    elif unit == "F":
        for t in x["threshold"]:
            for label in ("calm", "life"):
                bound = t["bounds"][label]
                yield t["setting"], label+" strict route crossing", "accuracy", (
                    bound["accuracy"] if bound else None), 6, None, dict(
                    vote_loss=bound["vote_loss"] if bound else None, reached=bound is not None)
    elif unit == "Frenew":
        for fee, counts in sorted(x["asking"].items()):
            for label, n in zip(("vote", "calm", "life"), counts):
                yield dict(fee=fee), "question wins on "+label, "settings", n, 2592, None, {}
    elif unit == "A4":
        for t in x["table"]:
            v = t["saving"]
            for j, transfer in enumerate(TRANSFERS):
                yield dict(transfer=transfer, share=t["share"]), "stable saving against tight", "cost", (
                    v["estimate"][j]), 16, [a[j] for a in v["interval"]], dict(recovery=t["recovery"][j])
    elif unit == "B":
        for w, v in sorted(x["contrasts"].items()):
            metric = "two-stage advantage" if w == "two" else "one-layer advantage"
            for j, transfer in enumerate(TRANSFERS):
                yield dict(transfer=transfer, world=w), metric, "nats per choice", (
                    v["estimate"][j]), 16, [a[j] for a in v["interval"]], dict(holm=None)
    elif unit == "Erepair":
        if not x["gate"]:
            for v in x["gates"]["failures"]:
                cell = (x["tables"][v["index"]]["cell"] if "index" in v else {"world": v["world"]})
                yield cell, v["endpoint"]+" failed check", "panels", v.get("positive"), v.get("available"), None, dict(
                    status="INSTRUMENT FAILED", reason=v.get("reason", "A control needs 200 estimates and at most 20 calls."),
                    index=v.get("index"), missing=200-v["available"] if "index" in v else None,
                    consumer="reply-length calibration", cutoff="under one hour versus over 24 hours",
                    availability="200 generated panels per cell", rival=v["world"],
                    limit="Failed control. No calibration.", action="Keep all E-dependent uses closed.",
                    rates=v.get("rates"), required=200 if "index" in v else None)
            return
        for t in x["tables"]:
            for k in incidents.ENDPOINTS:
                v = t["counts"][k]
                yield t["cell"], k+" calls", "panels", v["positive"] if v["available"] else None, v["available"], None, dict(
                    missing=t["n"]-v["available"], rejected_draws=t["rejected"].get(k),
                    consumer="reply-length calibration", cutoff="under one hour versus over 24 hours",
                    limit="Generated incidents. Writer resampling conditions on estimable regressions.")
    elif unit == "C100":
        for t in x["tables"]:
            v = c_counts(t)
            yield t["cell"], "mode detection", "panels", v["detected"], t["n"], None, {}
            if to == "T" and t["cell"]["world"] in ("own", "crowd"):
                yield t["cell"], "correct conditional panels", "panels", v["correct"], v["eligible"], None, dict(
                    features=v["stats"], consumer="take-over table", rival="other ending rule",
                    limit="Requires detection and a usable handover. Missing is not zero.",
                    action="Read entry entropy, fragile stay difference and handover with their counts.")
    elif unit == "B2":
        for c, v in x["tables"]:
            for j, n in enumerate(PREFIX):
                yield dict(c, trials=n), "one-layer selections", "agents", v["one"][j], 200, None, dict(
                    two=v["two"][j], tied=v["tied"][j])
    else:
        for t in x["tables"]:
            for k, v in sorted(t["counts"].items()):
                yield t["cell"], k+" calls", "panels", v["positive"], v["available"], None, {}


def rows(to, key, checks):
    for unit, (obj, proof) in zip(GROUPS[key], checks):
        if (unit.startswith(("F", "E")) and to != "T") or (unit == "Gtwo" and to != "S"):
            continue
        for i, (c, metric, currency, value, n, bounds, extra) in enumerate(readings(unit, obj["outcome"], to)):
            yield {"schema": "NS1.2", "from": "G", "to": to, "id": f"G-V37-{unit}-map-{i:04d}",
                   "revision": 1, "supersedes": None, "scope": "synthetic", "status": "DESCRIPTIVE ONLY",
                   "report": "INDEX.md", "population": encode(c).decode(), "target": TITLES[key],
                   "outcome": metric, "metric": metric, "unit": currency, "estimate": value,
                   "interval": bounds, "n": n, "direction": "descriptive", "gain_sign": metric,
                   "consumer": "generated method comparisons", "availability": "registered primary grid",
                   "cutoff": "held choices or independent panels", "horizon": "registered setting",
                   "rival": "paired competitor or control in the linked table", "limit": BELOW,
                   "reason": "Exact price or audited generated aggregate. Missing crossings stay empty.",
                   "action": "Read with the control and denominator for the same generator.",
                   "cost": {"charged": True, "shared_wave": unit+"-primary", "includes_replay": True,
                            "wave_cpu_seconds": obj["worker_cpu"]}, **extra}

def file_group(key, write=False):
    body, checks = document(key)
    page = DOC / (key + ".md")
    if page.exists():
        require(page.read_bytes() == body, "report changed")
    elif write:
        page.write_bytes(body)
    else:
        require(False, "missing report")
    if key.endswith("DIAGNOSIS"):
        return 0
    manifest = read(LEAF / "manifest.json")
    require(manifest["packet"] == PACKET and manifest["sender"] == "G", "leaf identity")
    old = validate_inventory(LEAF)
    proof = dict(report=sha(page), units={
        u: dict(audit=sha(evidence(u)), result=a["stages"]["primary"]["sha"])
        for u, (_, a) in zip(GROUPS[key], checks)})
    new = {to: list(rows(to, key, checks)) for to in ("S", "T")}
    size = sum(len(r) for r in new.values())
    require(size > 0, "no readings")
    if key in manifest:
        require(manifest[key] == proof and all(old["G", to, v["id"], 1] == encode(v)
                for to in new for v in new[to]), "old rows differ")
        return size
    require(write, "not filed")
    link = f"\n[**{TITLES[key]}**]({VERSION}{page.name}). "
    line2 = (f"{len(new['S'])} generated rows for S and {len(new['T'])} for T. "
             "Count each primary's cost once. See the report for controls and the limits on interpretation.\n")
    if key == "E_REPAIR":
        status = "INSTRUMENT FAILED. Only failed checks are supplied." if not checks[0][0]["outcome"]["gate"] else (
            "DESCRIPTIVE ONLY. Each count retains its availability and missing panel count.")
        line2 = "G-V37-E-1 · " + status + " " + line2
    if GROUPS[key][0] in controls.NAMES:
        claim = {"H_REPAIR":"H-1", "H_48":"H-2", "D_REPAIR":"D-1", "D3":"D-2"}[key]
        status = "INSTRUMENT FAILED" if checks[0][0]["state"] == "INSTRUMENT FAILED" else "DESCRIPTIVE ONLY"
        line2 = f"G-V37-{claim} · {status}. " + line2
    with TemporaryDirectory(dir=LEAF.parent) as temp:
        folder = Path(temp)
        index = (LEAF/"INDEX.md").read_bytes()
        if key == "E_REPAIR":
            index = index.replace(b"E awaits its own disposition.", b"See the E repair disposition below.")
        (folder/"INDEX.md").write_bytes(index + (link+line2).encode())
        for to in new:
            dest = f"to-{to}.jsonl"
            (folder/dest).write_bytes((LEAF/dest).read_bytes() + b"".join(encode(v)+b"\n" for v in new[to]))
        for name in manifest["files"]:
            path = folder / name
            manifest["files"][name] = dict(sha256=sha(path), bytes=path.stat().st_size,
                    count=len(path.read_bytes().splitlines()) if name.endswith(".jsonl") else 1)
        manifest[key] = proof
        manifest["updated_utc"] = utc()
        save(folder / "manifest.json", manifest)
        after = validate_inventory(folder)
        require(len(after) == len(old)+size and all(after[k] == v for k, v in old.items()), "inventory")
        require(validate_inventory(LEAF) == old, "concurrent writer")
        for name in (*manifest["files"], "manifest.json"):
            (folder/name).replace(LEAF/name)
    require(validate_inventory(LEAF) == after, "post-write inventory")
    return size


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("groups", choices=tuple(GROUPS), nargs="+")
    parser.add_argument("--file", action="store_true")
    args = parser.parse_args()
    with q.exclusive(HOME / "filing.lock"):
        for group in args.groups:
            print(group, file_group(group, args.file), "generated rows", flush=True)
