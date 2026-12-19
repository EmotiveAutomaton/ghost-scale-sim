"""File continuation evidence without modifying the original NS1 payload."""
from pathlib import Path
import json

from ghostscale.validation.soundingline.v35.protocol import (
    DOC, LOCAL, OUT, NOTICE, PHASES, digest, now, read, write)
from runners.run_v35 import ledger, priority, receipt, slot
from runners.report_v35 import interval

HERE = OUT / "continuation"
BASE = "7c3fe3940c0a1b6e87d6d66d5d77ae99a9c83413"
FIRST = ("reversal","rescue","inheritance","observer","pricing_r1")


def checked(name):
    proof = read(HERE / f"{name}_VALIDITY.json")
    assert proof["job"] == name and proof["base"] == BASE and proof["verified"]
    assert all(digest(p) == h for p,h in proof["source"].items())
    stages = proof["phases"]
    assert [r["phase"] for r in stages] == list(PHASES)
    assert all(set(r["pools"]) == {1} and not r["gpu"] and r["priority"] == "below normal" for r in stages)
    cells = HERE / f"{name}_CELLS.json"
    assert digest(cells) == stages[2]["aggregate"] == stages[3]["aggregate"]
    return read(cells)


def render(data):
    lines = [NOTICE, "", "# V35 · Reversal, recovery and transfer", "",
        "Would the result survive a stronger rival, a different history or a higher price? "
        "The following are descriptive follow-ups to the [opening](THEORY_RETURN.md). "
        "Each comparison excludes its pilot and passed byte replay. The 95% intervals "
        "resample eight fits and eight blocks of 25 held worlds independently, 2,000 times. "
        "Neither a positive interval nor an exact fixture upgrades a historical claim.", "",
        "## When the familiar source changes", "",
        "With perfect copying in the high regime, the following rows give the fraction of "
        "post-flip choices on which the learned gate or the change-point rival chose the wrong "
        "source. Excess is gate minus rival. Sixteen introductions cost 0.32 and are excluded "
        "from all 40 free decisions, including the eight scored after reversal.", "",
        "| Probability of staying | Gate | Change point | Excess error |",
        "|---:|---:|---:|---|"]
    for r in data["reversal"]["rows"]:
        if r["q"] == 1:
            a,b = (sum(x)/8 for x in r["first_eight"])
            lines.append(f"| {r['stay']} | {a:.4f} | {b:.4f} | {interval(r['excess'])} |")
    lines += ["", "At .95 the gate made more errors on average. The interval includes a tie. "
              "At copying shares up to .16 the optimal source never changes, so an old-source "
              "error is undefined. Those rows still measure disagreement with the optimum.", "",
              "## Replacing a learned memory", "",
              "The permutations preserve the exact observer’s belief, last vote and next-vote law. "
              "The columns show how often replacing the learned contribution of the first three "
              "votes changed the terminal decision. The targeted donor maximizes displacement "
              "of the scalar. The random donor changes the same field. The fifth vote is fresh "
              "in these rows. Persistence refers to training. The held target stays fixed.", "",
              "| Persistence | Fifth vote available | Targeted | Random | Excess change |",
              "|---:|---|---:|---:|---|"]
    for r in data["rescue"]["rows"]:
        if r["q"] == 0:
            a = r["arms"]
            lines.append(f"| {r['stay']} | {r['released']} | {a['far']['change']:.5f} | "
                         f"{a['random']['change']:.5f} | {interval(r['excess'])} |")
    lines += ["", "Restoration reproduced the original action in all 36 rows. At .95 with a fresh "
              "vote available the excess was small. Training at .2 produced a larger disruption "
              "without new evidence. The targeted donor also moves the value farther. The experiment "
              "does not separate a specialized procedure from sensitivity to perturbation size.", "",
              "## Does population selection improve the first action?", "",
              "Each population used 32 candidates, 16 generations and 16 lifetimes per generation. "
              "Scores average twelve layouts within each block. Entries give first-step fitness "
              "under population selection minus each rival. Local adaptation uses the same budget.", "",
              "| Physics | Test | Over random search | Over local adaptation |","|---|---|---|---|"]
    for r in data["inheritance"]["rows"]:
        lines.append(f"| {r['world']} | {r['graph']} | {interval(r['gains']['random'])} | {interval(r['gains']['local'])} |")
    lines += ["", "In BioRegime both comparisons with random search favored selection. Both intervals "
              "against local adaptation include zero. The changed mapping is announced after the "
              "first surprise, which limits conclusions about relearning.", "",
              "## Reading a partner", "",
              "A positive score reduction favors the inverse reader over direct regression. "
              "Calibration error averages absolute probability gaps over ten bins. Coverage is "
              "the fraction of next requests scored at least 0.10 away from even odds.", "",
              "| Physics | Test | Reduction in squared probability error | Inverse calibration error | Coverage |",
              "|---|---|---|---:|---:|"]
    for r in data["observer"]["rows"]:
        m = r["methods"]["inverse"]
        lines.append(f"| {r['world']} | {r['graph']} | {interval(r['gain'])} | {m[4]:.4f} | {m[8]:.4f} |")
    lines += ["", "Knowledge of the emission law helped on average. All five readers scored exactly "
              "50% on opposite hidden goals behind identical observations. This is a constructed limit.", "",
              "## Paying once for clearer observations", "",
              "The lead setting uses five coordinates, eight actuators, eight steps, observation "
              "noise 0.5 and a fee of 0.05 to halve that noise. Positive savings compare a policy "
              "allowed to prepare with one that cannot, after the fee. Harm counts individual "
              "trajectories on which the flexible rule cost more. Twelve new layouts share each fit.", "",
              "| Physics | Test | Fraction buying | Net savings | Harm |","|---|---|---:|---|---:|"]
    for r in data["pricing_r1"]["rows"]:
        if (r["h"],r["sd"],r["price"],r["d"],r["m"]) == (8,.5,.05,5,8):
            lines.append(f"| {r['world']} | {r['graph']} | {r['buy']:.2f} | {interval(r['gain'])} | {r['harm']:.2%} |")
    lines += ["", "All fits chose preparation in these rows. The 336 settings vary one dimension, "
              "actuator count or noise level at a time, with four fees and three nested horizons. "
              "The original pilot failed during indexing before a primary ran. Repair one averages "
              "training episodes before choosing each gain. The original cost and code remain recorded.", "",
              "## Evidence and use", "",
              "Sounding Line can check the reversal and selective stopping predictions. ToMpathy "
              "can compare observer errors, source selection and indistinguishable histories. "
              "Neither route implies receipt or use. The complete grids, checks and plans follow.", ""]
    for name in FIRST:
        source = "../../../results/v35/continuation/" + name
        lines.append(f"- [{name} plan]({name.upper()}_PLAN.md) · [cells]({source}_CELLS.json) · "
                     f"[verification]({source}_VALIDITY.json)")
    return ("\n".join(lines)+"\n").encode()


def file_batch():
    priority()
    with slot(LOCAL):
        data = {name:checked(name) for name in FIRST}
        for name in FIRST:
            root = LOCAL/"continuation"/name
            proof = read(HERE / f"{name}_VALIDITY.json")
            for entry in proof["phases"]:
                original = receipt(root,entry["phase"])
                assert all(original[k] == v for k,v in entry.items())
        failed, = (LOCAL/"cost").glob("pricing_pilot_*.json")
        bill = read(failed)
        root = LOCAL/"continuation"/"pricing"
        log = root/bill["id"]/"worker.log"
        assert bill["state"]=="failed" and "IndexError: shape mismatch" in log.read_text()
        assert receipt(root,"primary") is None
        write(DOC/"CONTINUATION.md",render(data))
        record = dict(verified=list(FIRST), opening_commit=BASE, as_of=now(), gear=1,
                      charged_seconds=ledger(), names="sealed", scope="first continuation",
                      failed_pilot=dict(job="pricing", reason="training episode axis retained", charge=bill["charged"],
                          log_sha256=digest(log), pins=read(root/"pins.json"), repair="pricing_r1"),
                      files={str(p.as_posix()):digest(p) for p in [DOC/"CONTINUATION.md",
                             *(HERE/f"{n}_{suffix}.json" for n in FIRST for suffix in ("VALIDITY","CELLS"))]})
        write(HERE/"BATCH_1.json",record)
        print("verified",list(data),"cumulative CPU-hours",sum(ledger().values())/3600)


if __name__=="__main__":
    file_batch()
