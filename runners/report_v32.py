"""Verify a finished V32 queue and file the three comparative maps."""
import argparse
import csv
import json
import time
from pathlib import Path

from ghostscale.validation.soundingline.v23 import runtime
from ghostscale.validation.soundingline.v23.common import digest, read
from ghostscale.validation.soundingline.v32.study import ANSWERS, SETTINGS
from ghostscale.validation.soundingline.v32.verify import compare
from ghostscale.validation.soundingline.v32.worlds import cells, identity

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/versions/v32-the-wrong-model"
OUT = ROOT / "results/v32"
METHOD = {"slopes": "Pooled slopes", "inverted": "Inverted model"}
SETTING = {"base": "Usual level", "dial": "Reaction dial", "share_0": "First need’s share"}


def json_file(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n", encoding="utf-8")


def baselines():
    result = {}
    for method, name, column in (("slopes","slopes","true_recovery_pooled"),
                                 ("inverted","settings","true_recovery")):
        path = DOC/"preflight"/f"pf_{name}_ext.txt"
        with path.open() as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if row["source"]=="DIARY" and row["K"]=="2" and row["spread"]=="MID" and row["setting"] in SETTINGS:
                    key = (method, int(row["count"]), row["setting"])
                    if key in result:
                        raise ValueError("Ambiguous supplied comparison")
                    result[key] = dict(mean=float(row[column]),fraction=float(row["share_recovery_ge_07"]),
                                       worlds=int(row["N_REP"]))
    if len(result) != 24:
        raise ValueError("Missing supplied comparisons")
    return result


def audit(state):
    a = read(state/"ACCEPTANCE.json")
    end = read(state/"QUEUE_COMPLETE.json")
    if end["holds"] or end["unrun"]:
        raise ValueError("Partial queue requires a scoped closeout")
    ids = {identity(c) for c in cells()}
    if ids != set(end["cells"]) or len(ids) != 52:
        raise ValueError("Missing or extra cells")
    maps, raw, world_scores = {}, {}, {}
    total_bytes = 0
    bind = digest(state/"ACCEPTANCE.json")
    for cell in cells():
        key = identity(cell)
        receipt = end["cells"][key]
        job = state/"jobs"/key
        path = job/"RESULT.json"
        if read(job/"COMPLETE.json") != receipt or receipt["state"] != "VERIFIED" or digest(path) != receipt["result_sha256"]:
            raise ValueError(f"Invalid terminal receipt {key}")
        r = read(path)
        if r["acceptance_sha256"] != bind or r["cell"] != cell or len(r["world_scores"]) != 20:
            raise ValueError(f"Result binds the wrong study {key}")
        compare(r["summary"], r["reconstruction"])
        if len(r["points"]) != 40:
            raise ValueError(f"Missing trace {key}")
        for w in range(20):
            left, right = (f"{w:02d}-{phase}.npz" for phase in ("original","replay"))
            if r["points"][left] != r["points"][right]:
                raise ValueError(f"Replay pair changed {key}")
            for name in (left, right):
                file = Path(a["external"])/key/name
                if digest(file) != r["points"][name]:
                    raise ValueError(f"Raw hash changed {key}/{name}")
                total_bytes += file.stat().st_size
        maps[key] = r["summary"]
        raw[key] = dict(result_sha256=digest(path), points=r["points"])
        world_scores[key] = r["world_scores"]
    return a, end, maps, raw, world_scores, total_bytes


def fmt(x):
    return "—" if x is None else f"{x:.3f}"


def delta(x, y):
    return None if x is None or y is None else x-y


def crossing(differences):
    if any(value is None for value in differences):
        return "unavailable"
    met = [i for i, x in enumerate(differences) if x >= 0]
    if not met:
        return ">120"
    i = met[0]
    bracket = ("≤14", "(14, 30]", "(30, 56]", "(56, 120]")[i]
    if any(x < 0 for x in differences[i+1:]):
        bracket += " (later reversal)"
    return bracket


def table(columns, rows):
    def row(values):
        return "| " + " | ".join(map(str,values)) + " |"
    return "\n".join([row(columns),row(["---"]*len(columns)),*(row(values) for values in rows)])


def curator_return(maps, findings, cpu_hours):
    heavy = maps["XA_14_two-thirds_0.0"]["slopes/base"]["mean"]
    ref = baselines()["slopes",14,"base"]["mean"]
    outcomes = findings["crossings"]
    share_by_56 = sum(outcomes["share_0"].get(k,0) for k in ("≤14","(14, 30]","(30, 56]"))
    dial_still_behind = sum(maps[f"XC_120_two-thirds_{sd}"]["0.6/dial/watch"]["mean"] <
                            maps[f"XC_120_two-thirds_{sd}"]["0.6/dial/ask"]["mean"] for sd in (0.0,0.5))
    mixed = maps["XB_30"]
    reaction = [mixed[f"mixed/{method}/reaction"]["mean"] for method in METHOD]
    exposure = [mixed[f"mixed/{method}/exposure"]["mean"] for method in METHOD]
    within = max(abs(mixed[f"{group}/{method}/exposure"]["mean"]) for group in ("exposed","reactive") for method in METHOD)
    def count(n, whole):
        if n == whole:
            return {6:"all six",2:"both"}[whole]
        return f"{n} of {whole}"
    return (f"Codex ran the two unchanged fits in Gear 2 using the approved one-rating-per-day rule. "
            f"All 52 cells passed full replay and independent reconstruction in {cpu_hours:.2f} of the 16 CPU-hours. "
            f"With 14 days, no shared prompt noise and two thirds of ratings at the floor, the pooled-slopes reader’s "
            f"rank correlation with true usual level fell from {ref:.2f} in the benchmark to {heavy:.2f}. "
            f"At 30 occasions, both fits tracked true reaction strength (rank correlations {min(reaction):.2f}–{max(reaction):.2f}). "
            f"Their association with exposure averaged {sum(exposure)/2:.2f} across maker types and was at most {within:.2f} within either type. "
            f"In these simulated diaries, watching matched a question of reliability 0.6 by day 14 for usual level in "
            f"{count(outcomes['base'].get('≤14',0),6)} conditions and by day 56 for need share in {count(share_by_56,6)}. "
            f"Asking about reaction strength still beat 120 days of watching in {count(dial_still_behind,2)} heavy-floor conditions.")


def render(maps):
    baseline = baselines()
    xa, xb, xc, missed = [], [], [], []
    crossed = {}
    largest_gap = None
    for c in cells():
        key = identity(c)
        t = c["days"]
        scores = maps[key]
        if c["family"] == "XA":
            for name, r in scores.items():
                method, setting = name.split("/")
                ref = baseline[method,t,setting]
                loss = delta(r["mean"], ref["mean"])
                if loss is not None and (largest_gap is None or loss < largest_gap[-1]):
                    largest_gap = (key, method, setting, r["mean"], ref["mean"], loss)
                if ref["mean"] >= 0.7 and (r["mean"] is None or r["mean"] < 0.7):
                    missed.append((key,method,setting))
                xa.append([c["floor"],c["shared_sd"],t,METHOD[method],SETTING[setting],
                           fmt(r["mean"]),fmt(ref["mean"]),fmt(loss),f'{r["at_bar"]}/20',fmt(ref["fraction"])])
        elif c["family"] == "XB":
            for name, r in scores.items():
                group,method,target=name.split("/")
                ref = baseline[method,t,"dial"]["mean"] if target == "reaction" else None
                xb.append([t,group,METHOD[method],target,fmt(r["mean"]),fmt(ref),fmt(delta(r["mean"],ref)),f'{r["at_bar"]}/20'])
        else:
            for rel,pulled in ANSWERS:
                scenario = str(rel)+("-pulled" if pulled else "")
                for setting in SETTINGS:
                    prefix = f"{scenario}/{setting}/"
                    rows = [scores[prefix+k] for k in ("ask","watch","combined")]
                    ref = baseline["inverted",t,setting]["mean"]
                    tag = (c["floor"],c["shared_sd"],scenario,setting)
                    if tag not in crossed:
                        differences = []
                        for day in (14,30,56,120):
                            other = maps[identity(dict(c, days=day))]
                            differences.append(delta(other[prefix+"watch"]["mean"], other[prefix+"ask"]["mean"]))
                        crossed[tag] = crossing(differences)
                    xc.append([c["floor"],c["shared_sd"],t,scenario,SETTING[setting],
                               *(fmt(r["mean"]) for r in rows),fmt(ref),fmt(delta(rows[1]["mean"],ref)),
                               "/".join(str(r["at_bar"]) for r in rows), crossed[tag]])
    mixed = maps["XB_30"]
    tells = [
        f"XA found {len(missed)} reader–setting comparisons where the supplied mean met 0.70 and the V31 diary fell below it. "
        "These crossings flag the corresponding observation counts for caution in real diaries.",
        "At 30 occasions in XB’s equal mixture, reaction and exposure correlated with the fitted dial at "
        + " and ".join(fmt(mixed[f"mixed/slopes/{k}"]["mean"]) for k in ("reaction","exposure"))
        + " for pooled slopes, and "
        + " and ".join(fmt(mixed[f"mixed/inverted/{k}"]["mean"]) for k in ("reaction","exposure"))
        + " for the inverted model. The within-type rows show how much of the pooled association survives within each population."
    ]
    c60 = {}
    for setting in SETTINGS:
        values = [v for (f,sd,sc,k),v in crossed.items() if sc=="0.6" and k==setting]
        c60[setting] = {v:values.count(v) for v in sorted(set(values))}
    tells.append("At reliability 0.6, watching still trailed asking about the first need’s share at every sampled count in "
                 +str(c60["share_0"].get(">120",0))+" of six floor/noise settings. "
                 +"Watching had caught up on usual level by the first 14-day measurement in "
                 +str(sum(n for k,n in c60["base"].items() if k.startswith("≤14")))+" of six. "
                 +"Where the comparison stays right-censored, asking remains the more accurate option through the observed diary lengths.")
    headers = [
        ("XA · Diary recovery",tells[0],"Each row is a floor, shared-noise standard deviation, diary length, reader and target. Recovery is the mean within-world Spearman rank correlation between the fitted and planted setting. Difference is here minus the matched middle-spread diary. The last two columns give the count out of 20 reaching 0.70 here and the corresponding fraction in the supplied worlds.",
         ["Floor","Noise SD","Days","Reader","Target","Here","Bundle","Difference","At bar here","Bundle fraction"],xa),
        ("XB · Exposure and reaction",tells[1],"Rows separate the mixed population and each maker type. The target is the true exposure rate or reaction strength, and the estimate is always the fitted dial. The bundle’s dial recovery is a contextual comparison for reaction. A dash marks the missing exposure comparator.",
         ["Occasions","Population","Reader","Dial against","Here","Bundle","Difference","At bar here"],xb),
        ("XC · One question versus watching",tells[2],"Each row compares the answer alone, the inverted fit alone and their precision-weighted combination in the same XA world. The reference and difference apply only to watching. Counts at 0.70 are shown in ask/watch/combined order, each out of 20 worlds. The last column brackets the first sampled match using the mean correlations. A later reversal means watching fell below asking again. The bundle contains no question or combination benchmark.",
         ["Floor","Noise SD","Days","Reliability","Target","Ask","Watch","Combined","Bundle watch","Watch difference","At bar A/W/C","Days to match"],xc)]
    sections = [f"## {title}\n\n{tell}\n\n{caption}\n\n"+table(columns,rows)
                for title,tell,caption,columns,rows in headers]
    return sections, dict(tells=tells, crossings=c60, missed=missed, largest_drop=largest_gap)


def close(state):
    runtime.below_normal()
    filed = OUT / "FINAL_VALIDITY.json"
    if filed.exists():
        prior = read(filed)
        if prior["approval_sha256"] != digest(state/"ACCEPTANCE.json"):
            raise ValueError("Filed results belong to another acceptance")
        if not all(digest(OUT/name) == value for name, value in prior["result_files"].items()):
            raise ValueError("A filed result changed")
        if (DOC/"THEORY_RETURN.md").exists():
            print("V32 is already filed.")
            return
    a, end, maps, raw, worlds, storage = audit(state)
    sections, findings = render(maps)
    OUT.mkdir(exist_ok=True)
    json_file(OUT/"CELL_SUMMARIES.json", maps)
    json_file(OUT/"WORLD_SCORES.json", worlds)
    json_file(OUT/"TRACE_HASHES.json", raw)
    json_file(OUT/"TELLS.json", findings)
    total = end["cpu_seconds"]+time.process_time()
    if total >= 16*3600:
        raise ValueError("CPU ceiling exhausted")
    proof = dict(version="V32", passed=True, cells={"XA":24,"XB":4,"XC":24}, worlds_per_cell=20,
                 unique_maker_worlds=560, reused_XA_worlds=480, original_replay_pairs=1040,
                 raw_files_rehashed=2080, raw_bytes=storage, measured_and_conservatively_charged_cpu_seconds=total,
                 queue_cpu_seconds=end["cpu_seconds"], approval_sha256=digest(state/"ACCEPTANCE.json"),
                 scientific_sources_sha256=a["source_manifest_sha256"], queue_end=end["at"],
                 environment={k:v for k,v in read(state/"ENVIRONMENT.json").items() if k in ("python","numpy","scipy")},
                 scope="Constructed-method calibration; three families, no general human inference.",
                 result_files={p.name:digest(p) for p in (OUT/"CELL_SUMMARIES.json",OUT/"WORLD_SCORES.json",OUT/"TRACE_HASHES.json",OUT/"TELLS.json")})
    intro = ("# V32 · What a wrong model costs\n\nHow well do the two supplied readers recover a person's settings when the diary follows V31’s equations, and how many observations match one noisy answer? "
             "The 52 cells passed full seed replay and independent summary reconstruction. XA and XB used 560 independent maker worlds of 300 people. XC reused all 480 XA worlds. "
             f"The build, checks, queue and final evidence audit used {total/3600:.3f} CPU-hours under the 16-hour ceiling. "
             "The comparison uses 20 worlds per cell here. The supplied pooled-slopes reference used 30 worlds of 500 people, and the supplied inverted-model reference used 12 worlds of 300 people, dropping to eight worlds at 120 days. "
             "The approved one-rating export selected a response independently at each occasion and labeled its event. Each method saw the same selected ratings. "
             "Results describe the readers on these constructed populations. The changed observation rule, events, floors and signal-to-noise ratio all contribute to the benchmark difference. "
             "The tested reliability and mapping from reactivities to a dial and share are assumptions. Recovery in people remains open. "
             "[Protocol](README.md) · [Validity receipt](../../../results/v32/FINAL_VALIDITY.json) · [Complete summaries and denominators](../../../results/v32/CELL_SUMMARIES.json).")
    heading, detail = intro.split("\n\n",1)
    paragraph = curator_return(maps, findings, total/3600)
    (DOC/"THEORY_RETURN.md").write_text(heading+"\n\n"+paragraph+"\n\n## Study and limits\n\n"+detail+"\n\n"+"\n\n".join(sections)+"\n",encoding="utf-8")
    json_file(OUT/"FINAL_VALIDITY.json",proof)
    print(json.dumps(dict(cpu_hours=total/3600,tells=findings["tells"],crossings=findings["crossings"],
                          largest_drop=findings["largest_drop"]),ensure_ascii=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state",type=Path)
    close(parser.parse_args().state.resolve())
