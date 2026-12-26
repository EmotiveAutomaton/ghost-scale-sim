"""One-choice observers for the frozen V40 policies. Python standard library only."""

import argparse
import hashlib
import json
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results" / "v40"
# SHA-256 of each canonical table, as filed in VERIFY.json (not the trial archives).
TABLES = {
    "J1": ("J1_CELLS.json", "73dfcbbc5e330f5e7b72e40f2ad7cced6cb8d63fb544b55f939474a3f45c265f"),
    "J2": ("J2_TRANSFER.json", "f4fdc84608c6730d3cfe75db73afaa18896239e1c588aeb0e4b6bfad7bc541c4"),
    "J4": ("J4_INVERTED.json", "762f86bf82d74d3464dba8626d192171edd8f6b8fedab54bd40cd042300f3422"),
}
MODELS = {
    3: "z_scalar_event_act",
    4: "z_scalar_event_feat",
    6: "z_state_feat",
    7: "z_state_feat_additive",
    8: "option-channel-pomdp",
}
ARMS = ("No gain", "Elsewhere", "Repair")
# Gross rewards in feature order: confront, probe, call, withdraw, bypass.
# Each pair gives R then S. These are the normal target() values before inversion.
BASELINE = (
    ((0.35, 1, 0, 0, 0), (0, 1, 0, 0, 0)),  # Competence
    ((1, 0, 0, 0, 0), (0, 0, 0, 1, 0)),     # Status
    ((0.35, 0, 1, 0, 0), (0, 0, 1, 0, 0)),  # Belonging
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(unit):
    name, expected = TABLES[unit]
    raw = (RESULTS / name).read_bytes().rstrip(b"\r\n")
    require(hashlib.sha256(raw).hexdigest() == expected, f"{unit} table changed")
    return json.loads(raw)


def accuracy(laws, needs):
    """Uniform need and event. Marginalize the event before choosing the need."""
    return math.fsum(
        max(laws[h, 0][a] + laws[h, 1][a] for h in needs)
        for a in range(len(next(iter(laws.values()))))
    ) / (2 * len(needs))


def net(p, obstacle, rewards):
    """J4 net utility on the five-action menu. Undo the slot and effort rotations."""
    costs = (0.15, 0.20, 0.25, 0.20)
    return math.fsum(
        p[(j + obstacle + 1) % 5] * (reward - (costs[(j - obstacle) % 4] if j < 4 else 0))
        for j, reward in enumerate(rewards)
    )


def check_payoffs():
    for row in load("J4")["rows"]:
        _, obstacle, _, _ = row["id"]
        value = net(row["p"], obstacle, (-2, 0, 0, 1, 0))
        require(abs(value - row["net"]) < 1e-12, "J4 inverted payoff mismatch")


def readout(unit, practice):
    data = load(unit)
    published = {tuple(x["id"]): x["accuracy"][0][0] for x in data.get("observer", [])}
    blocks = {}
    for row in data["rows"]:
        g, regime, h, event, arm, obstacle, u, model, held = row["id"]
        if u != practice or model not in MODELS or regime == 1:
            continue
        # J2 also contains a practiced neighbor in each fold. Never expose the fold
        # label to the observer or score that neighbor as a held-out choice.
        if unit == "J2" and held != 2 * h + event:
            continue
        p = row["p"][0]
        require(len(p) == g + 2 and min(p) >= 0 and abs(math.fsum(p) - 1) < 1e-12, "law")
        key = g, regime, arm, obstacle, u, model
        block = blocks.setdefault(key, {})
        require((h, event) not in block, "duplicate policy")
        block[h, event] = p

    for regime in ((0, 2) if unit == "J1" else (0,)):
        for arm, label in enumerate(ARMS):
            for model, name in MODELS.items():
                for n in (2, 3):
                    g = n if unit == "J1" else 3
                    needs = range(3 - n, 3)
                    scores, values = [], []
                    for obstacle in range(4):
                        key = g, regime, arm, obstacle, practice, model
                        laws = blocks[key]
                        require(len(laws) == 2 * g, "incomplete crossed policies")
                        score = accuracy(laws, needs)
                        if unit == "J1":
                            require(abs(score - published[key]) < 1e-12, "J1 observer mismatch")
                        else:
                            values.extend(
                                net(laws[h, e], obstacle, BASELINE[h][e])
                                for h in needs for e in (0, 1)
                            )
                        scores.append(score)
                    yield dict(
                        unit=unit, regime="W-D" if regime == 0 else "W-BOTH", arm=label,
                        practice=practice, model=name, needs=n, actions=g + 2,
                        accuracy_pct=25 * math.fsum(scores),
                        by_obstacle_pct=[100 * v for v in scores],
                        baseline_net=math.fsum(values) / len(values) if values else None,
                    )


def tables(rows):
    for metric, digits in (("accuracy_pct", 2), ("baseline_net", 4)):
        grouped = {}
        for row in rows:
            if row[metric] is not None:
                key = row["unit"], row["regime"], row["arm"]
                grouped.setdefault(key, []).append(format(row[metric], f".{digits}f"))
        print("| Study | Regime | Gain | Scalar slot | Scalar feature | State table | Additive | Option |")
        print("|---|---|---|---:|---:|---:|---:|---:|")
        for key, values in grouped.items():
            pairs = [a + " / " + b for a, b in zip(values[::2], values[1::2])]
            print("| " + " | ".join([*key, *pairs]) + " |")
        print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practice", type=int, choices=(20, 80, 200), default=200)
    parser.add_argument("--json", action="store_true", help="Include each obstacle at full precision")
    args = parser.parse_args()
    check_payoffs()
    rows = [r for unit in ("J1", "J2") for r in readout(unit, args.practice)]
    if args.json:
        print(json.dumps(rows, sort_keys=True, allow_nan=False))
    else:
        tables(rows)


if __name__ == "__main__":
    main()
