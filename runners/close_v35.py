"""File the finite V35 queue without replacing the opening release or revising verdicts."""
import json
from collections import Counter
from pathlib import Path

from ghostscale.validation.soundingline.v35.protocol import CUTOFF, LIMIT, IDS, encode
from runners.report_v35_continuation import (
    BASE, FIRST, HERE, DOC, LOCAL, OUT, NOTICE, checked, digest, interval, ledger, now, priority, read, slot, write)
from runners.freeze_v35 import LOCK, SECOND
from runners.return_v35 import extensions
from runners.report_v35 import load
from runners.run_v35 import receipt
from runners.resume_v35_layouts import hold

ALL = (*FIRST, *SECOND, "probes")
FROZEN = "879cf3c903eb21b6869c3d7cf3136044138e1fda"
RELEASE = Path("docs/exchange/NS1/G/continuation")
STATUS = HERE/"CURRENT_STATUS.json"


def reconcile():
    lock = read(LOCK)
    assert lock["verified_jobs"] == 45 and all(digest(p)==v for p,v in lock["sources"].items())
    assert digest(DOC/"RIVALS.md")==lock["report"]
    for f in "ABCDEFGHI":
        load(f)
    q = extensions()[0]
    for job,record in q["held"].items():
        assert hold(job)==record
    data = {job:checked(job) for job in ALL}
    assert data["probes"]["lock"] == digest(LOCK)
    assert lock["frozen"] == data["readiness"]
    assert lock["models"] == data["benchmark"]["models"]
    jobs = {p.name[0]:p for p in (LOCAL/"capsules").iterdir() if p.is_dir()}
    jobs.update({k:LOCAL/"extra"/k for k in q["verified"]})
    jobs.update({k:LOCAL/k for k in ("selection","persistence")})
    jobs.update({k:LOCAL/"continuation"/k for k in ALL})
    stages = Counter()
    for key,root in jobs.items():
        store = OUT if len(key)==1 else HERE if key in ALL else OUT/"extensions"
        proof = read(store/(key+"_VALIDITY.json"))
        assert proof["source"] == read(root/"pins.json")
        assert all(digest(root/"source"/p)==v for p,v in proof["source"].items())
        for r in proof["phases"]:
            orig = receipt(root,r["phase"])
            assert all(orig[k]==v for k,v in r.items())
            bill = read(LOCAL/"cost"/(orig["id"]+".json"))
            assert bill["state"]=="complete" and abs(bill["charged"]-orig["cpu"]-2)<1e-10
            stages[r["phase"]] += 1
    assert len(jobs)==46 and stages["primary"]==stages["replay"]==stages["verify"]==len(jobs)
    costs = ledger()
    assert all(costs[k]<=limit*3600 for k,limit in LIMIT.items())
    bills = Counter(read(p)["state"] for p in (LOCAL/"cost").glob("*.json"))
    assert not bills["reserved"] and bills["failed"] == 13
    opening = read(OUT/"CURRENT_STATUS.json")
    units = dict(opening["units"])
    units.update({"I-names":"post-freeze consequence probes, no identity recovery",
                  "B-swap":"opening plus reversal grid and one independent precision doubling",
                  "E-rescue":"matched learned memory intervention, specialized cause unresolved",
                  "D-rate":"matched four-way comparison, count unresolved",
                  "I-reader":"new emission reconstruction, calibration and exact twin limit",
                  "F-body":"opening and 336 pricing cells after one pilot repair",
                  "F-value":"revaluation and learned consequence profiles",
                  "H-inherit":"two population schedules, random and local rivals",
                  "G-partner":"one-shot controls and paired contingent reward study"})
    assert set(units)==set(IDS)
    status = dict(version="V35", stage="finite queue drained", gear=1, active_workers=0, gpu=False,
            units=units, verified_jobs=list(jobs), receipts=dict(stages), cost_records=dict(bills),
            charged_cpu_seconds=costs, charged_cpu_hours=sum(costs.values())/3600, ceiling_cpu_hours=LIMIT,
            original_cutoffs_utc_epoch=CUTOFF, as_of_utc=now(), held_pilots=list(q["held"]),
            engineering_repair="pricing pilot episode reduction, pricing_r1 verified",
            pending=[], mechanism_count="unresolved", family_wide_claims=[], historical_claims_changed=False,
            discovery_commit=FROZEN, opening_commit=BASE, lock=digest(LOCK),
            unopened_external_comparisons=True, sibling_receipts=[], probe_hash=digest(HERE/"probes_CELLS.json"),
            limitations=["No valid one-bit estimates for twelve low-noise layouts",
                "Supplied roles, action menus and consequences limit identification",
                "No complete family-wide superiority or hardware speed claim",
                "Names cannot distinguish identical numerical consequences"])
    return data,status


def interpretation(z):
    by = {(r["probe"],r["weight"],r["rule"]):r for r in z["rows"]}
    lines = [NOTICE,"","# V35 · What the frozen policies can distinguish", "",
        "The [discovery record](DISCOVERY_LOCK.json) bound 45 verified jobs before these tests. "
        "The [probe plan](PROBES_PLAN.md) assigns a proposed meaning to a numerical change. "
        "No name was a training feature, target or choice of model. Several names specify the same "
        "change. The policy cannot distinguish those readings.", "",
        "Each entry gives the change in the fraction choosing the proposed action on 200 new offers. "
        "The first two fitted columns use a quadratic model with either zero or half weight on "
        "external benefit. The third uses the simpler linear model with half weight. The last "
        "column uses exact expected utility with half weight. Intervals cross eight fits and eight "
        "blocks of 25 offers, with 2,000 resamples. The same offers were used throughout.", "",
        "| Proposed reading | Private | With external benefit and 95% interval | Linear | Exact |",
        "|---|---:|---|---:|---:|"]
    for key in dict.fromkeys(r["probe"] for r in z["rows"]):
        pr = by[key,0.,"quadratic"]
        both = by[key,.5,"quadratic"]
        linear = by[key,.5,"linear"]
        lines.append(f"| {key} | {pr['change']['mean']:.5f} | {interval(both['change'])} | "
                     f"{linear['change']['mean']:.5f} | {both['exact']:.5f} |")
    lines += ["", "The same loss reduction produced identical responses under FEAR, PLAY and DISGUST. "
              "Help and correction shared a change in external relief. Reciprocation, display and "
              "reopening shared the same gain probability. An informative new check and independent "
              "verification were identical. These equalities follow from the inputs. The unmatched "
              "identity change had no effect, and no fitted rule accepted the fee-only offer.", "",
              "The labels attach to the consequences an analyst chose. The agent received no clock, "
              "responsibility judgment, partner identity, visibility cue, violation history or contact "
              "indicator. A test that varies those features at fixed consequences could distinguish "
              "more than this model does. None of the rows establishes an emotion or a count of mechanisms.", "",
              "[All rows](../../../results/v35/continuation/probes_CELLS.json) · "
              "[Checks](../../../results/v35/continuation/probes_VALIDITY.json)", ""]
    return "\n".join(lines).encode()


def exchange(data,status):
    rows = {k:[] for k in ("S","T")}
    def add(targets,key,metric,score,rival,n,report,unit,limit,scope="held-out"):
        for target in targets:
            row = dict(schema="NS1.1",id=key,revision=1,supersedes=None,
                    consumer="SOURCE / RELEASE" if target=="S" else "TP216–219, TP222",
                    scope=scope,status="descriptive",population="constructed V35 episodes",
                    cutoff="before scored action",outcome=metric,metric=metric,unit=unit,
                    direction="lower" if key=="B-swap-double" else "higher",estimate=score["mean"],
                    interval=score["interval"],n=n,reason="95% crossed seed and world-block interval",
                    rival=rival,limit=limit,action="verify only",
                    report="../../../../versions/v35-search-and-control/"+report+".md")
            row.update({"from":"G","to":target})
            rows[target].append(row)
    add("ST","B-swap-double","excess error after reversal",data["precision"]["rows"][0]["excess"],
        "hazard-aware source choice",400,"RIVALS","per decision","16 fits, no true-side feedback")
    e = next(r for r in data["rescue"]["rows"] if r["q"]==0 and r["stay"]==.95 and r["released"])
    add("ST","E-rescue-matched","excess change of terminal action",e["excess"],"random matched swap",
        200,"CONTINUATION","per decision","intervention magnitude differs","synthetic")
    add("S","G-contingency","increase in helping rate",data["reciprocity"]["rows"][0]["contrast"],
        "action-independent reward",200,"RIVALS","per decision","assigned incentives","synthetic")
    for r in data["benchmark"]["interactions"]:
        add("T",r["family"]+"-four-"+r["graph"],"extra hard gain in BioRegime",r["gain"],
            "development-selected rival",2400,"RIVALS","per episode","12 layouts averaged inside each block")
    for r in data["observer"]["rows"]:
        add("T","I-calibration-"+r["world"]+"-"+r["graph"],"Brier score reduction",r["gain"],
            "direct history",200,"CONTINUATION","per prediction","inverse reader knows the law")
    for target,items in rows.items():
        write(RELEASE/f"to-{target}.jsonl",b"".join(encode(r) for r in items))
    write(RELEASE/"INDEX.md",(NOTICE+"\n\n# NS1 · V35 continuation\n\n"
          "The [opening sender record](../INDEX.md) remains unchanged. These rows extend the "
          "opening with new identifiers. Sounding Line can compare reversal, state intervention "
          "and contingent reward. ToMpathy can compare source choice, state intervention, "
          "observer error and the cost of different controllers. Each row links its report. "
          "All planned held observations in these rows were retained. Twelve earlier pilots "
          "had no supported estimate. One later pricing pilot was repaired. See the "
          "[return](../../../../versions/v35-search-and-control/WEEKEND_RETURN.md) for exclusions "
          "and open limits. Publication does not establish receipt or independent use.\n").encode())
    paths = [RELEASE/f for f in ("INDEX.md","to-S.jsonl","to-T.jsonl")]
    paths += [DOC/f for f in ("DISCOVERY_LOCK.json","WEEKEND_RETURN.md","CONTINUATION.md","RIVALS.md","PROBES.md")]
    paths += sorted(HERE.glob("*.json"))
    pins = {p:h for k in ALL for p,h in read(HERE/f"{k}_VALIDITY.json")["source"].items()}
    write(RELEASE/"manifest.json",dict(schema="NS1.1",sender="G",utc=status["as_of_utc"],
        registration_commit=FROZEN,registration_scope="pre-interpretation freeze, earlier plans bound locally before runs",
        source_and_operator_pins=pins,release_class="synthetic aggregates",seed_split="V35 CRC32 v1",
        files={p.as_posix():dict(bytes=p.stat().st_size,sha256=digest(p)) for p in paths}))


if __name__=="__main__":
    priority()
    with slot(LOCAL):
        data,status = reconcile()
        write(DOC/"PROBES.md",interpretation(data["probes"]))
        write(STATUS,(json.dumps(status,indent=2)+"\n").encode())
        exchange(data,status)
        print(status["receipts"],status["charged_cpu_hours"])
