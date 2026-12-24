"""This is a demonstration in a made world, not evidence about people."""

from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import numpy as np
from . import protocol as p
from .matched_windfalls import MODELS, REG, require
from . import WARNING, BUILD

DESCRIPTIONS = (
    "Legacy recursion and arithmetic",
    "Matched unfamiliar transfers",
    "Held pairs and extinction",
    "Noisy trajectories",
    "Inverted payoffs",
    "Bonus, cost and precision",
    "Partial gains",
    "Reading errors",
)


def table(book):
    lines = [
        "| Unit | Description | Status | Max analytic discrepancy | Warrant |",
        "|---|---|---|---:|---|",
    ]
    for u, label in zip(("J0", *p.ORDER), DESCRIPTIONS):
        x = book.get(u, {})
        error = x.get("error")
        value = "—" if error is None else f"{error:.3g}"
        lines.append(
            f'| {u} | {label} | {x.get("state","bound")} | {value} | {x.get("warrant","DESCRIPTIVE ONLY")} |'
        )
    return lines


def status(token, book):
    p.page(p.DOC / "STATUS.md", "V40 · Status", [f"Registration `{token}`", "", *table(book)])


def get(unit):
    return p.read(p.OUT / (p.FILES[unit] + ".json"))


def avg(a):
    return float(np.mean(a))


def findings():
    one = get("J1")
    two = get("J2")
    three = get("J3")
    four = get("J4")
    # Aggregate equally over layouts and crossed cells, without mixing the two grids.
    matched = [row for row in one["matched"] if row["id"][0] == 3 and row["id"][3] == 200]
    tv = [
        [
            avg([v for x in matched if x["id"][1] == r and x["id"][4] == m for v in x["tv"]])
            for m in range(9)
        ]
        for r in range(3)
    ]
    obs = {}
    for g in (2, 3):
        for w in range(3):
            subset = [
                x["accuracy"]
                for x in one["observer"]
                if x["id"][0:3] == [g, 0, w] and x["id"][4:] == [200, 8]
            ]
            obs[f"{g}-{w}"] = np.mean(subset, 0).tolist()
    primary = [
        row
        for row in one["rows"]
        if row["id"][:2] == [3, 0] and row["id"][4] == 1 and row["id"][6] == 200
    ]
    performance = {}
    for m, name in enumerate(MODELS):
        rows = [x for x in primary if x["id"][7] == m]
        performance[name] = np.mean([x["scores"] for x in rows], axis=0).tolist()
    lost = []
    for m in range(9):
        rows = [x for x in two["rows"] if x["id"][6:8] == [200, m] and x["id"][4] == 0]
        miss = [x for x in rows if 2 * x["id"][2] + x["id"][3] == x["id"][-1]]
        seen = [x for x in rows if 2 * x["id"][2] + x["id"][3] != x["id"][-1]]
        lost.append([avg([x["regret"][j] for x in bank]) for bank in (miss, seen) for j in (0, 19)])
    curves = []
    decoding = []
    for m in (6, 8):
        curves.append(
            np.mean(
                [x["means"] for x in three["rows"] if x["id"][:3] == [1, 0, 1] and x["id"][4] == m], 0
            ).tolist()
        )
        decoding.append(
            np.mean(
                [x["accuracy"] for x in three["decoding"] if x["id"][0] == 1 and x["id"][2] == m], 0
            ).tolist()
        )
    pay = [avg([x["net"] for x in four["rows"] if x["id"][2:] == [200, m]]) for m in range(9)]
    crn = avg([x["common_help"][0] for x in primary if x["id"][7] == 8 and x["id"][2:4] == [2, 1]])
    primary_all = [x for x in one["rows"] if x["id"][:4] == [3, 0, 2, 1] and x["id"][6:8] == [200, 8]]
    independent = [
        avg([x["counts"][0][(2 + x["id"][5] + 1) % 5] / 40000 for x in primary_all if x["id"][4] == w])
        for w in (1, 2)
    ]
    return dict(
        tv=tv,
        decoder=obs,
        performance=performance,
        regret=lost,
        curves=curves,
        trajectory=decoding,
        pay=pay,
        controls=one["controls"],
        interaction=one["participant_interaction"],
        crn=crn,
        independent=independent[0] - independent[1],
        clusters=two["clusters"],
    )


def reserve():
    r1 = get("R1")["rows"]
    r2 = get("R2")["rows"]
    r3 = get("R3")["rows"]
    rates = [x["recovery"] for x in r1]
    cut = [x["id"] for x in r1 if x["recovery"] >= 0.80]
    x = [v["open"] for v in r2 if v["id"][1:] == [2, 0]]
    return dict(
        recovered=len(cut),
        total=len(rates),
        range=[min(rates), max(rates)],
        open=x,
        errors=[[v["id"], [float(z[0]) for z in v["elsewhere_minus_restore"]]] for v in r3],
    )


def summary(z):
    tv = z["tv"][0]
    decoder = z["decoder"]["3-1"]
    return [
        WARNING,
        "We gave the agents the same information and the same chances to learn.",
        "We changed which button produced each outcome.",
        "One gain fixed the original problem. The other put the same value somewhere else.",
        f"The burden-only rule changed its choices by {tv[1]:.1%} between these gains.",
        f"The source-specific rule changed its choices by {tv[8]:.1%}.",
        "Asking for help and leaving alone counted as separate choices.",
        f"After five choices, an observer identified the affected need {decoder[1][0]:.1%} of the time.",
        f"After twenty choices that figure was {decoder[2][0]:.1%}.",
        f'After repair it was {z["decoder"]["3-2"][2][0]:.1%}.',
        "A rule can learn every practiced case and still miss a new combination.",
        WARNING,
    ]


def report(token, book, verified, closed=None):
    z = findings()
    ctrl = z["controls"]
    v = z["tv"][0]
    lines = [
        "## Outside reader",
        "",
        "~~~text",
        *summary(z),
        "~~~",
        "",
        "## Design and calibration",
        "",
        "Each primary layout contains 200 panels of 200 generated participants. Forty excluded panels precede every layout. R1 uses 500 primary panels. All intervals below use 2,000 participant resamples.",
        "",
        f'Zero bonus called {ctrl["calls"][0]}/200 and fungible truth called {ctrl["calls"][1]}/200. The pool was {ctrl["pooled"]}/400 against 35. The per-bank limit was 20.',
        "",
        "| Bonus | Gain over a, nats | Five-choice need accuracy | Three-way estimate | Panels above .005 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in ctrl["dose"]:
        lines.append("| " + " | ".join(f"{x:.5f}" for x in row) + " |")
    lines += [
        "",
        "## Unfamiliar obstacles",
        "",
        "Total variation uses the full three-need grid and 200 training examples. Scores use W-D elsewhere and all four obstacles. Lower log loss, Brier score and calibration error are better. Expected log loss uses the exact option law. Noisy scores use the independent synthetic mixture.",
        "",
        "| Model | W-D | W-L1 | W-BOTH | Expected nats | Sample nats | Brier | ECE | Noisy nats |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m, name in enumerate(MODELS):
        t = z["performance"][name]
        lines.append(
            "| "
            + name
            + " | "
            + " | ".join(f"{x:.5f}" for x in [*[v[m] for v in z["tv"]], t[2][0], *t[0], t[1][0]])
            + " |"
        )
    lines += [
        "",
        "W-L1 equates the raw sum of gaps. Quadratic costs end at 20 and 28. The gamma and urgency formulas use quadratic cost, so the conjectured invariance in this column does not follow. The raw-gap comparison appears in R3.",
        "",
        f'For help after a Belonging loss, the independent elsewhere-minus-repair estimate was {z["independent"]:.5f}. The separate common-draw sensitivity was {z["crn"]:.5f}.',
        "",
        f'The help interaction on the small grid was {z["interaction"][0]:.5f} with 95% interval [{z["interaction"][1]:.5f}, {z["interaction"][2]:.5f}]. It subtracts the R contrast from S, the Status contrast from Belonging, and repair from elsewhere.',
        "",
        "| Needs | Gain | Need at 1 | At 5 | At 20 | Event at 1 | At 5 | At 20 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, y in z["decoder"].items():
        lines.append(
            f'| {key[0]} | {("none","elsewhere","repair")[int(key[-1])]} | '
            + " | ".join(f"{q[j]:.3%}" for j in (0, 1) for q in y)
            + " |"
        )
    lines += [
        "",
        "## Transfer, extinction and inversion",
        "",
        "The first four numerical columns are excess expected loss at 200 examples, in nats per trial. The interval column gives sampled mean loss and a 95% participant interval over all twenty turns for the held Status obstruction on Obs-B without a windfall. Welfare is the inverted-world net reward after effort, averaged across needs and layouts.",
        "",
        "| Reader | Missing 1 | Missing 20 | Practiced 1 | Practiced 20 | Twenty turns | Net welfare |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for m, name in enumerate(MODELS):
        _, center, lo, hi = z["clusters"][m]
        lines.append(
            f"| {name} | "
            + " | ".join(f"{a:.5f}" for a in z["regret"][m])
            + f' | {center:.4f} [{lo:.4f}, {hi:.4f}] | {z["pay"][m]:.4f} |'
        )
    lines += [
        "",
        "## Six noisy steps",
        "",
        "For the Status obstruction with a matched gain elsewhere, control, free energy and cumulative handover are reported after each reading. Step one precedes noisy evidence. Prefix decoding uses two disjoint participant folds across all six pairs.",
        "",
        "| Policy | Turn | Control | Free energy | Handover | Need decoding | Event decoding |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for i, model in enumerate(("Flat", "Option")):
        for t, (curve, dec) in enumerate(zip(z["curves"][i], z["trajectory"][i])):
            lines.append(
                f"| {model} | {t+1} | "
                + " | ".join(f"{a:.5f}" for a in [curve[0], curve[2], curve[3], *dec])
                + " |"
            )
    if closed:
        sensitivity = reserve()
        lines += [
            "",
            "## Reserve",
            "",
            f'{sensitivity["recovered"]} of {sensitivity["total"]} settings cleared .005 nats in at least 80% of 500 panels. Across the six partial repair doses the source stayed open in the sequence {sensitivity["open"]}. At 150% the elsewhere intervention uses a second reserve gap.',
            "",
            "| Measurement SD | Source flip | Linear gate | Scalar help difference | Option help difference |",
            "|---:|---:|---|---:|---:|",
        ]
        for (sd, flip, linear), diff in sensitivity["errors"]:
            lines.append(f"| {sd} | {flip} | {bool(linear)} | {diff[0]:.5f} | {diff[1]:.5f} |")
    lines += [
        "",
        "## Reads to S and T",
        "",
        "W17-NONFUNG-1, -3 and -4 can compare equalized endpoints, distinct help and withdrawal, and action remapping. For ToMpathy the useful comparison is with a feature learner at matched exposure. The inverted setting tests vulnerability to errors in the assumed rewards. No choice rule here has been established for people.",
        "",
        "## Verification",
        "",
        f'Standard-library maximum absolute discrepancy {verified["maximum"]:.4g}.',
        "",
        "~~~text",
        "python ghostscale/validation/soundingline/v40/reproduce_v40.py results/v40/J1_CELLS.json results/v40/J2_TRANSFER.json",
        "~~~",
        "",
        f"Registration `{token}`. SHA-256 original and replay digests follow.",
        "",
    ]
    for u, row in book.items():
        if "original" in row:
            lines.append(f'- {u} · `{row["original"]}` and `{row["replay"]}`')
    lines += ["", "## Unit status", "", *table(book)]
    if closed:
        lines += ["", f'The V40 sidecar emptied at {closed["utc"]} UTC and {closed["pacific"]} Pacific.']
    for name in ("J", "THEORY_RETURN"):
        p.page(p.DOC / (name + ".md"), f"V40 · {name.replace('_',' ')}", lines)
    return z


def inventory(token, book, closed=None, z=None):
    folder = p.LEAF / ("02-close" if closed else "01-bind")
    lines = [
        WARNING,
        "",
        "# V40 · Generated comparisons",
        "",
        "DESCRIPTIVE ONLY",
        "",
        "## What follows from the build",
        "",
        BUILD,
        "",
        *table(book),
    ]
    if closed:
        lines += ["", f'V40 completed at {closed["utc"]} UTC and {closed["pacific"]} Pacific.']
    items = {"INDEX.md": (("\n".join(lines) + "\n").encode(), 1)}
    for to in ("S", "T"):
        records = []
        if z:
            for i, name in enumerate(MODELS):
                records.append(
                    dict(
                        schema="NS1.2",
                        id=f"G-V40-J-{i}",
                        revision=1,
                        supersedes=None,
                        scope="synthetic",
                        status="DESCRIPTIVE ONLY",
                        population="W-D full unfamiliar, U=200",
                        target="Equal quadratic relief",
                        outcome=name,
                        n=200,
                        metric="total variation",
                        direction="higher",
                        unit="probability",
                        estimate=z["tv"][0][i],
                        interval=None,
                        gain_sign="separation",
                        consumer="W17-NONFUNG" if to == "S" else "feature transfer",
                        availability="Exact generated choice laws",
                        cutoff="Forty excluded pilots per layout",
                        horizon="One and twenty turns",
                        rival="Frozen contextual learners",
                        limit=WARNING,
                        reason="Analytic total variation averaged over the crossed layouts",
                        action="Inspect the calibration and interval tables",
                        cost=dict(
                            charged=True, includes_replay=True, stage_cpu_seconds=book["J1"]["cpu"]
                        ),
                        report="INDEX.md",
                        aggregate=dict(
                            performance=z["performance"][name],
                            all_tv=[a[i] for a in z["tv"]],
                            inverted_net=z["pay"][i],
                            regret=z["regret"][i],
                            interaction=z["interaction"],
                        ),
                        result_sha256=book["J1"]["table"],
                        **{"from": "G", "to": to},
                    )
                )
        items["to-" + to + ".jsonl"] = (b"".join(p.encode(x) + b"\n" for x in records), len(records))
    files = {}
    for name, (body, n) in items.items():
        p.write(folder / name, body)
        files[name] = dict(sha256=p.digest(body), count=n, bytes=len(body))
    receipt = dict(
        schema="NS1.2",
        sender="G",
        source="V40",
        registration=token,
        packet=p.PACKET,
        split_version="40 excluded, 200 primary, 500 R1",
        seed="CRC32 complete roster",
        release_class="checked generated aggregates",
        files=files,
        units={u: p.digest(p.encode(x)) for u, x in book.items()},
        created_utc=p.read(p.OUT / "T0.json")["utc"],
        closed=closed,
    )
    p.write(folder / "manifest.json", receipt)
    for name, info in files.items():
        require(p.sha(folder / name) == info["sha256"], "inventory changed")
    return p.sha(folder / "manifest.json")
