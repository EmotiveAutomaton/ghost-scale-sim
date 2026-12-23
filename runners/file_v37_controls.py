"""This is a demonstration in a made world, not evidence about people."""
from ghostscale.validation.soundingline.v37.base import OUT, ROOT, PACKET, TRANSFERS, require, sha, read
from ghostscale.validation.soundingline.v37 import h, d, comparisons
from runners import run_v37 as q

DIRECTORY = OUT/"control-repairs"
NAMES = {"Hrepair": "H", "Drepair": "D", "H48": "H48", "D3": "D3"}


def stage(unit, name):
    return DIRECTORY/NAMES[unit]/(name+".json")


def checked(unit):
    tag = NAMES[unit]
    plan = read(OUT/"plans/CONTROL_REPAIRS.json")
    token = plan.pop("identity")
    require(q.seal(plan) == token and plan["packet"] == PACKET, "plan")
    proof = read(stage(unit, "audit"))
    require(proof["registration"] == token and proof["unit"] == tag and proof["packet"] == PACKET and
            proof["verifier"] == plan["pins"]["runners/repair_v37_controls.py"] ==
            sha(ROOT/"runners/repair_v37_controls.py"), "repair review")
    if tag in ("H", "D"):
        prior = sha(OUT/(tag+"_FOLLOW_AUDIT.json"))
    else:
        parent = tag[0]+"repair"
        require(checked(parent)[0]["state"] == "verified", "repair gate")
        prior = sha(stage(parent, "audit"))
    roster = plan["plans"][tag]["stages"]
    require(set(proof["stages"]) == set(roster), "repair stages")
    for s in ("cut", "pilot", "screen", "primary"):
        if s not in roster:
            continue
        receipt = proof["stages"][s]
        file = stage(unit, s)
        obj = read(file)
        require(obj["parent"] == token and obj["packet"] == PACKET and obj["prior"] == prior and
                obj["unit"] == tag and obj["stage"] == s and obj["cells"] == q.seal(roster[s]) and
                sha(file) == receipt["sha"] and len(obj["receipts"]) == receipt["chunks"] and
                obj["worker_cpu"] == receipt["cpu"] and obj["overhead_cpu"] == receipt["overhead_cpu"] and
                obj["complete"] == receipt["count"] == sum(n for c,n in roster[s]) and
                obj["state"] == receipt["state"] == (proof["state"] if s == "primary" else "verified"),
                "repair receipt")
        prior = receipt["sha"]
    return obj, proof


def number(x):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.5f}"
    return str(x)


def row(*values):
    return "|"+"|".join(map(number, values))+"|"


def bargaining(unit, x):
    tables = x["tables"]
    n = 24 if unit == "Hrepair" else 48
    require([c for c,v in tables] == list(h.cells(n)), "shares")
    for c, v in tables:
        require((v["mediating"] is None) == (c["share"] == 0) and
                (v["partisan"] is None) == (c["share"] == 1) and
                (v["limits"] is None) == (c["share"] in (0,1)), "undefined types")
        if v["limits"] is not None:
            require(v["within"] == (v["limits"][0] > -.02*v["partisan"]), "margin")
        require(c["world"] != "common" or v["joint"] == 36, "common order")
    tipping = h.tipping(tables) if n == 24 else {"0": next((c["share"] for c,v in tables if v["within"]), None)}
    if n == 24:
        null, = [v for c,v in tables if c["world"] == "labels"]
        pilot = read(stage(unit, "pilot"))["outcome"]["labels"]
        require(x["gate"] == (null["false_calls"] <= 20) and x["tipping"] == tipping, "label check")
        summary = (f"Reassigning balanced labels on the same {n}-user games gave "
                   f"{null['false_calls']} false calls in 200 truthful panels. The independent group "
                   f"bootstrap gave {null['original_calls']} on those same panels.")
        intro = [summary, "", "## H3 · Random labels", "",
                 f"The [original check](H_DIAGNOSIS.md) had 25 calls in 200. The [one repair](CONTROL_REPAIRS.md) "
                 "holds every payoff and pairing fixed and reassigns twelve labels 2,000 times per panel. "
                 f"Of 40 excluded null pilots, the new and original tests called {pilot['repaired_calls']} and "
                 f"{pilot['original_calls']}. The primary limit is 20 of 200. "
                 "The earlier 25 calls came from different panels. Only the two calculations on the "
                 "same fresh panels isolate the effect of changing the interval."]
        if not x["gate"]:
            return intro+["", "## What follows from the build", "",
                          "The labels never alter truthful play. No tipping share or 48-user reserve is admitted."]
    else:
        summary = ("At 48 users without memory, " +
                   ("no mixed share met the points margin." if tipping["0"] is None else
                    f"the smallest tested mediating share within the points margin was {tipping['0']:g}."))
        intro = [summary, "", "The [24-user repair](H_REPAIR.md) qualified this five-setting reserve."]
    lines = intro+["", "## Shares and memory", "",
                   "Each setting uses 200 panels of 200 rounds after 40 excluded pilots. "
                   "A mediating assistant submits the true ranking. A partisan uses the most profitable "
                   "ranking against past submissions. M and P give points per user per round. "
                   "The two shortfall rates count individual scores below 18. Joint gives total points per pair. "
                   "Temptation compares partisan points against a mediator with mediator points in mediator pairs. "
                   "Missing comparisons have a dash.", "",
                   "| Orders | M share | Memory | M | P | M short | P short | Joint | Temptation | M less P, 95% |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for c,v in tables:
        if c["world"] == "labels":
            continue
        limits = v["limits"]
        lines.append(row(c["world"], f"{c['share']:g}", c["memory"], *(v[key] for key in (
            "mediating","partisan","short_m","short_p","joint","temptation")),
            None if limits is None else f"[{limits[0]:.5f}, {limits[1]:.5f}]"))
    lines += ["", "## First tested share within the margin", "",
              "The lower limit of 2,000 whole-panel draws must exceed minus 2% of partisan points. "
              "The endpoints cannot supply a comparison. A dash means no tested share qualified.", "",
              "| Remembered rounds | Share |", "|---:|---:|"]
    lines += [row(m, tipping[m]) for m in sorted(tipping, key=int)]
    return lines+["", "## What follows from the build", "",
                  "With a common order every split gives 36 points jointly. Disclosure and refusal use the "
                  "chosen rules. They determine who can decline a round without fixing the observed gaps."]


def attention(x):
    cuts = read(stage("Drepair", "cut"))["outcome"]
    pilots = read(stage("Drepair", "pilot"))["outcome"]
    empty = x["contrasts"]["none"]
    missing = [(k,i) for k in d.NAMES[1:] for i,v in enumerate(empty[k]["estimate"]) if v > .005]
    require(x["gate"] == (not missing), "D empty world")
    free = x["contrasts"]["attended"]["free"]
    if missing:
        key, j = missing[0]
        label = "label-free" if key == "free" else key
        transfer = ("the new graph", "changed roles")[j]
        headline = (f"In the no-switch control on {transfer}, the {label} reader saved "
                    f"{empty[key]['estimate'][j]:.5f} nats per decision, exceeding the .005 limit. "
                    "D3 and the joint Holm decision remain closed.")
    else:
        headline = (f"In the attended world, the label-free reader saved {free['estimate'][0]:.5f} nats per choice "
                    f"on the new graph and {free['estimate'][1]:.5f} on changed roles against the calibrated plain reader.")
    lines = [headline, "", "## D1 · Baseline and controls", "",
             "The [original no-switch check](D_DIAGNOSIS.md) missed the margin on changed roles. "
             "The [single repair](CONTROL_REPAIRS.md) gave every reader the same symmetric starting counts, "
             "chosen on 40 stable panels per transfer. Another 40 panels per transfer set the reader weights. "
             "Every forecast uses only earlier choices. These are held-half log losses on the stable panels.", "",
             "| Transfer | Initial count per move | Loss at one | Selected loss | Label-free cutoff |",
             "|---|---:|---:|---:|---:|"]
    for t in TRANSFERS:
        cut = cuts[t]
        lines.append(row(t, cut["prior"], cut["risk"][2], min(cut["risk"]), cut["free"]))
    lines += ["", "Each saving is plain loss less reader loss in nats per choice. Increment is callout loss "
              "less combined loss. Intervals use 2,000 paired draws of the 16 fits and 16 held blocks. "
              "The no-switch check requires each mean saving against plain to be at most .005 on each transfer. "
              "The two other comparisons require a saving above .005 with a positive lower limit on both transfers.", "",
              "| Generator | Reader | New graph, 95% | Changed roles, 95% |", "|---|---|---|---|"]
    for world in d.WORLDS:
        for name,v in x["contrasts"][world].items():
            lines.append(row(world, "label-free" if name == "free" else name, *(f"{v['estimate'][j]:.5f} [{v['interval'][0][j]:.5f}, "
                                           f"{v['interval'][1][j]:.5f}]" for j in range(2))))
    if x["gate"]:
        holm = comparisons.holm(read(OUT/"A1_PRIMARY.json")["outcome"], x,
                                read(OUT/"continuation/B/primary.json")["outcome"])
        require(holm == x["holm"], "joint decision")
        lines += ["", "## D2 · Share of the oracle saving", "",
                  "Where the oracle saving is zero or negative the ratio stays empty. "
                  "The callout weights carry to D3 unchanged.", "",
                  "| Transfer | Label-free | Callout | Callout weight | Mean attention fee per life |",
                  "|---|---:|---:|---:|---:|"]
        for i,t in enumerate(TRANSFERS):
            lines.append(row(t, x["oracle_share"]["free"][i], x["oracle_share"]["callout"][i],
                             pilots[t]["attended"]["callout"], x["charges"]["attended"][i]))
        lines += ["", "In the attended generator, adding the horizon weight to the callout reader "
                  + ("cleared" if x["incremental"] else "missed") + " the cost test.", "",
                  "## Joint Holm calculation", "",
                  "The calculation uses the original [A1](A1.md) and [B1](B.md) results with the qualified "
                  "D1 repair. Each lead must also meet its own margin on both transfers.", "",
                  "| Lead | Tail share | Limit | Step passed | Own test | Both |", "|---|---:|---:|---|---|---|"]
        for k,v in sorted(holm.items(), key=lambda kv: kv[1]["alpha"]):
            lines.append(row(k, v["share"], v["alpha"], v["step"], v["own"], v["met"]))
    else:
        lines += ["", "All ten no-switch comparisons are retained as diagnostics. The other counts and "
                  "estimates have no qualified interpretation. D2 cannot establish an oracle share. "
                  "The one repair is exhausted. The original A1 and B1 records keep their separate results."]
    return lines+["", "## What follows from the build", "",
                  "Callouts increase the chance of attending in the attended generator. The horizon rival "
                  "ignores them. These rules leave open how much of the forecast gain a reader can recover."]


def probes(x):
    lines = ["", "", "## D3 · Callout counts", "",
             "Each panel uses the second half of 160 decisions. The callout and plain forecasts use the "
             "same [D1 settings](D_REPAIR.md). Each count gives panels with a positive lower limit among "
             "200, using 2,000 whole-agent resamples per panel. A dash marks no crossing at 160 of 200.", "",
             "| Transfer | Agents | First | 1 | 2 | 4 | 8 | 16 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    hits = 0
    for t in TRANSFERS:
        for n in (80,200,800):
            curve = {c["count"]:v["positive"] for c,v in x["tables"] if c["transfer"] == t and c["users"] == n}
            require(sorted(curve) == [1,2,4,8,16], "D3 counts")
            first = next((k for k in sorted(curve) if curve[k] >= 160), None)
            require(first == x["first"][f"{t}-{n}"], "D3 threshold")
            hits += first is not None
            lines.append(row(t,n,first,*(curve[k] for k in sorted(curve))))
    lines[0] = f"The callout reader reached four detections in five at a tested count in {hits} of six transfer and population settings."
    return lines+["", "## What follows from the build", "",
                  "The number of callouts is fixed. Their placement and the observed advantage vary. "
                  "These synthetic counts cannot set a minimum sample size for real editors."]


def readings(unit, x, to):
    if unit in ("Hrepair", "H48"):
        for cell,v in x["tables"]:
            if cell["world"] == "labels":
                extra = dict(original=v["original_calls"], maximum=20, consumer="random label check")
                if not x["gate"]:
                    extra.update(status="INSTRUMENT FAILED", limit="Label check failed. No point comparisons.")
                yield cell, "random label differences", "panels", v["false_calls"], 200, None, extra
            elif x.get("gate", True):
                yield cell, "joint points", "points per pair", v["joint"], 200, None, dict(
                    mediating=v["mediating"], partisan=v["partisan"], temptation=v["temptation"],
                    short_m=v["short_m"], short_p=v["short_p"], difference_limits=v["limits"], within=v["within"],
                    consumer="generated bargaining comparisons", cutoff="200 rounds per panel",
                    limit="One-type settings have no between-type comparison.")
    elif unit == "Drepair":
        for w, prices in x["contrasts"].items():
            if not x["gate"] and w != "none":
                continue
            for key, v in prices.items():
                if not x["gate"] and key == "increment":
                    continue
                for i, t in enumerate(TRANSFERS):
                    extra = dict(rival="callout" if key == "increment" else "plain", cutoff="decisions 31-60",
                                 availability="16 fits crossed with 16 held blocks", consumer="generated reader checks")
                    if not x["gate"]:
                        extra.update(status="INSTRUMENT FAILED", limit="No-switch check failed. No D3 calibration.")
                    yield dict(world=w, transfer=t), key+" saving", "nats per choice", v["estimate"][i], 16, [
                        side[i] for side in v["interval"]], extra
    elif unit == "D3" and to == "S":
        for c,v in x["tables"]:
            yield c, "positive lower limits", "panels", v["positive"], v["n"], None, dict(
                consumer="CALLOUT", availability="Generated 160-decision lives", cutoff="decisions 81-160",
                limit="A simulation frequency cannot establish a sample-size floor for real editors.")
