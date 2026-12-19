"""Verify and bind the completed anonymous comparison before any interpretive probe."""
from runners.report_v35_continuation import (
    HERE, FIRST, DOC, LOCAL, OUT, NOTICE, checked, digest, interval, ledger, now, priority, read, slot, write)
from runners.return_v35 import extensions
from runners.report_v35 import load

SECOND = ("benchmark","precision","reciprocity","readiness")
LOCK = DOC/"DISCOVERY_LOCK.json"


def report(data):
    grid = data["benchmark"]
    lines = [NOTICE, "", "# V35 · Comparing the full set of fitted rivals", "",
        "## Does hard routing gain more in the harder world?", "",
        "No clear difference appeared. In seven of eight tests hard routing had higher average "
        "cost than the competitor chosen on development data. In the eighth, E on the new "
        "BioRegime topology, the gain was small and its interval included zero.", "",
        f"Each message carried {grid['bits']:.8f} empirical bits per step. The models shared "
        "31 stored coefficients, a batch rank transformation, the actuator inverse, a training "
        "budget and an activation schedule. The four output rules pick one command, mix all "
        "commands, mix the top two or use an ordinary continuous neural layer. E retains state. "
        "Neither the four units nor the measured rate identifies a procedure count. The rate "
        "does not condition on past messages. No inference-time savings are claimed.", "",
        "The first four numeric columns are mean eight-step costs. The last is the cost of "
        "the development-selected rival minus hard cost. Higher values favor hard routing. "
        "Intervals are descriptive 95% crossed bootstraps from 2,000 draws of eight training "
        "seeds and eight blocks of 25 worlds. Twelve layouts are averaged inside each block.", "",
        "| Family | World | Test | Hard | Smooth | Top two | Neural | Hard gain |",
        "|---|---|---|---:|---:|---:|---:|---|"]
    for r in grid["rows"]:
        costs = " | ".join(f"{v[1]:.4f}" for v in r["prefix_costs"])
        lines.append(f"| {r['family']} | {r['world']} | {r['graph']} | {costs} | {interval(r['gain'])} |")
    lines += ["","Subtracting the Iso gain from the BioRegime gain tests the proposed difference. "
              "All four intervals include a tie.", "",
              "| Family | Test | Additional gain in BioRegime |","|---|---|---|"]
    for r in grid["interactions"]:
        lines.append(f"| {r['family']} | {r['graph']} | {interval(r['gain'])} |")
    row, = data["precision"]["rows"]
    lines += ["","## Did the excess reversal error repeat?", "",
        "The [first transfer test](CONTINUATION.md) gave 0.070 excess errors per choice at "
        "high persistence and perfect copying. With 16 new fits and 16 blocks of 25 new "
        f"worlds, the estimate was {interval(row['excess'])}. Both intervals included a tie. "
        "This limits any inference that a habitual response caused the lag. The two estimates "
        "remain separate.", "", "## Does it matter whether help changes a future payment?", "",
        "In the supplied incentive model, all fitted private-return actors helped an effective "
        "responsive partner and none helped when the same marginal payment was replayed independently. "
        "Adding a direct benefit for the partner sustained help in both cases. Adding a responsibility "
        "bonus could elicit a costly act even without leverage. In this model a future with "
        "action-independent payments and no future have the same action contrast. The "
        "difference follows from the assigned rewards. It does not identify real motives.", "",
        "## What does the actor learn about consequences?", "",
        "Entries give the reduction in expected regret when a quadratic rule replaces a linear "
        "one. Probabilities and magnitudes are provided separately, so the product terms give "
        "a known representational advantage. The policy is estimated on noisy outcomes.", "",
        "| External benefit weight | Held probabilities | Regret reduction |","|---:|---|---|"]
    for r in data["readiness"]["rows"]:
        lines.append(f"| {r['weight']} | {r['key']} | {interval(r['gain'])} |")
    lines += ["", "## Frozen evidence", "",
        "All four checks excluded their pilots and reproduced the primary outputs byte for byte. "
        "The [discovery lock](DISCOVERY_LOCK.json) binds the simulated policies, profiles and "
        "evidence before interpretive tests. The matched rivals and partner comparison inform "
        "ToMpathy’s resource and action choices. The reversal contrast informs Sounding Line’s "
        "source checks. No downstream use is inferred.", ""]
    for name in SECOND:
        link = "../../../results/v35/continuation/"+name
        lines.append(f"- [{name} plan]({name.upper()}_PLAN.md) · [cells]({link}_CELLS.json) · "
                     f"[verification]({link}_VALIDITY.json)")
    return ("\n".join(lines)+"\n").encode()


def freeze():
    priority()
    with slot(LOCAL):
        assert not LOCK.exists() and not (HERE/"probes_CELLS.json").exists()
        for f in "ABCDEFGHI":
            load(f)
        extensions()
        all_data = {k:checked(k) for k in (*FIRST,*SECOND)}
        files = [p for p in OUT.rglob("*.json") if p.name.endswith(("_CELLS.json","_VALIDITY.json"))]
        assert len(files)==90
        write(DOC/"RIVALS.md",report(all_data))
        record = dict(utc=now(),scope="anonymous simulated policies and response profiles before interpretation",
                      verified_jobs=len(files)//2, sources={p.as_posix():digest(p) for p in sorted(files)},
                      charges=ledger(), frozen=all_data["readiness"], models=all_data["benchmark"]["models"],
                      report=digest(DOC/"RIVALS.md"), maker=digest("runners/freeze_v35.py"))
        write(LOCK,record,new=True)
        print(record["verified_jobs"],digest(LOCK))


if __name__=="__main__":
    freeze()
