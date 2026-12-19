"""Checked local V35 opening return. It does not publish or admit new science."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from ghostscale.validation.soundingline.v35.protocol import (
    DOC, IDS, LOCAL, NOTICE, OUT, PHASES, UNITS, digest, encode, now, read, write)
from runners import run_v35_extensions as layouts
from runners import run_v35_persistence as persistence
from runners import run_v35_selection as selection
from runners.audit_v35 import audit
from runners.report_v35 import BASE, interval, load
from runners.run_v35 import ledger, priority, slot

STORE = layouts.STORE
LINK = "../../../results/v35/extensions/"


def check_series(stem, pins, order=PHASES):
    proof = read(STORE / f"{stem}_VALIDITY.json")
    phases = proof["phases"]
    assert proof["verified"] and proof["source"] == pins
    assert [r["phase"] for r in phases] == list(order)
    assert all(r["pools"] and set(r["pools"]) == {1} and not r.get("gpu") for r in phases)
    path = STORE / f"{stem}_CELLS.json"
    assert phases[2]["aggregate"] == phases[3]["aggregate"] == digest(path)
    if "profile" in order:
        assert phases[-1]["aggregate"] == digest(STORE / f"{stem}_PROFILE.json")
    return read(path)


def extensions():
    q = read(STORE / "QUEUE.json")
    held = read(STORE / "HELD.json")
    assert not q["pending"] and q["held"] == held and q["recovery_driver"] == digest("runners/resume_v35_layouts.py")
    keys = q["verified"]
    assert len(set(keys) | set(held)) == len(keys) + len(held) == len(layouts.JOB)
    assert set(keys) | set(held) == set(layouts.JOB)
    for k, item in held.items():
        assert item["source"] == layouts.sources(k) and item["phase"] == "pilot"
        assert item["job"] == k and layouts.JOB[k][1] == .25 and not layouts.verified(k)
        assert not (STORE / f"{k}_CELLS.json").exists()
    diag = read(STORE / "RATE_DIAGNOSTIC.json")
    assert diag["unit"] in held and diag["source"] == digest("runners/diagnose_v35_rate.py")
    assert diag["observed_max"] < diag["target"] and diag["n"] == sum(diag["bins"])
    series = {}
    for key in keys:
        assert layouts.verified(key)
        series[key] = check_series(key, layouts.sources(key))
    restore = series.pop("D-return")
    selected = check_series("selection", selection.sources(), selection.ORDER)
    profile = read(STORE / "selection_PROFILE.json")
    learned = check_series("persistence", persistence.sources())
    return q, diag, series, restore, selected, profile, learned


def summarize(series):
    groups = defaultdict(list)
    for k, z in series.items():
        assert (z["layout"], z["noise"]) == layouts.JOB[k] and len(z["rows"]) == 12
        for r in z["rows"]:
            assert r["max_rate_error"] < .0001
            assert abs(r["gains"][1] - r["gains"][0] - r["interaction"]["mean"]) < 1e-10
            groups[z["noise"], r["horizon"], r["family"], r["graph"]].append((k, r))
    result = []
    for (sd, h, f, graph), items in sorted(groups.items()):
        assert len({k for k, _ in items}) == len(items) == 12
        delta = [r["interaction"]["mean"] for _, r in items]
        result.append(dict(noise=sd, horizon=h, family=f, graph=graph,
                           iso=mean(r["gains"][0] for _, r in items),
                           bio=mean(r["gains"][1] for _, r in items),
                           difference=mean(delta), positive=sum(d > 0 for d in delta),
                           minimum=min(delta), maximum=max(delta), layouts=[k for k, _ in items]))
    assert len(result) == 24
    return result


def tables(q, diag, summaries, restore, selected, profile, learned):
    lines = [NOTICE, "", "# V35 · How much did discrete control buy?", "",
             "## The same decoder across twelve new layouts", "",
             "Each gain is smooth cost minus hard cost over eight voluntary steps at one bit per step. "
             "The difference subtracts the Iso gain from the BioRegime gain. Positive values favor "
             "the predicted direction. The range is across layouts. Each layout uses eight training "
             "seeds and eight blocks of 25 worlds. The seeds recur across layouts. The measurements "
             "at four, eight and sixteen steps share prefixes. These are descriptive averages.", "",
             "| Noise SD | Family | Unseen structure | Iso | BioRegime | Difference | Positive layouts | Range |",
             "|---:|---|---|---:|---:|---:|---:|---|"]
    for r in summaries:
        if r["horizon"] == 8:
            lines.append(f"| {r['noise']} | {r['family']} | {r['graph']} | {r['iso']:.5f} | {r['bio']:.5f} | "
                         f"{r['difference']:.5f} | {r['positive']}/12 | {r['minimum']:.5f} to {r['maximum']:.5f} |")
    lines += ["", "At ordinary noise the average advantage increased in all four rows, "
              "including a small edge for hard decoding in Iso itself. Every range crossed zero. "
              "At twice the noise the D ordering reversed and the E difference was small.", "",
              f"All {len(q['held'])} lower-noise pilots (SD 0.25) stopped before scoring. In the first "
              f"diagnosis the 40 excluded histories occupied two nearest bins, 19 and 21. "
              f"The largest information value in the extended search was {diag['observed_max']:.7f} bits. "
              "This is a limitation of the tested channel and batch. These cells have no effect estimate. "
              "Only the first failure received the extended search.", "",
              f"[All horizons]({LINK}SUMMARY.json) · [Queue]({LINK}QUEUE.json) · "
              f"[Held cells]({LINK}HELD.json) · [Excluded diagnostic]({LINK}RATE_DIAGNOSTIC.json)", "",
              "## How many commands did development select?", "",
              "A split of a command table pays 0.001 per free command vector. Each cell counts the winners "
              "over eight training seeds at the same one-bit rate. The held comparison uses the best "
              "discrete candidate selected on development against the smooth alternative. Reported "
              "held costs exclude the development penalty. The 95% intervals cross seeds and world blocks.", "",
              "| Family | World | Unpriced winners | With price | Topology gain | Roles gain |",
              "|---|---|---|---|---|---|"]
    for group in selected["choices"]:
        f, world = group["family"], group["world"]
        def tally(key):
            c = Counter(s[key] for s in group["selection"])
            return ", ".join(f"{k} × {c[k]}" for k in ("1", "2", "4", "8", "16", "smooth") if c[k])
        gains = {r["graph"]:interval(r["gain"]) for r in selected["comparisons"]
                 if r["family"] == f and r["world"] == world}
        lines.append(f"| {f} | {world} | {tally('raw')} | {tally('penalized')} | "
                     f"{gains['topology']} | {gains['roles']} |")
    lines += ["", "All eight intervals include zero. The response counter recovered each planted count "
              "in 200 of 200 panels and called the smooth control single. Two overlapping binary "
              "components produced three response levels in every panel. Counting levels cannot "
              "identify their generating mechanisms.", "",
              f"[Selection plan](SPLIT_PLAN.md) · [Scores]({LINK}selection_CELLS.json) · "
              f"[Checks]({LINK}selection_VALIDITY.json) · [Profile]({LINK}selection_PROFILE.json)", "",
              "## Does a learned commitment improve the return?", "",
              f"The separate direct search achieved {learned['bits']:.8f} empirical bits per step "
              "using a ranked batch of 200. Each competitor had 31 parameters, four available commands "
              "and the same cost observations, search, memory allocation and arithmetic. The hard rule "
              "selects one command. The smooth rule weights all four continuously. E can carry the "
              "previous weights. D starts afresh. The last two columns subtract intact cost from the "
              "cost of resetting memory at every step. A positive value favors persistence.", "",
              "| Family | World | Test | Zero | Hard | Smooth | Gain and 95% interval | Hard reset | Smooth reset |",
              "|---|---|---|---:|---:|---:|---|---|---|"]
    for r in learned["rows"]:
        reset = [interval(r["reset"][k]) if r["reset"] else "—" for k in ("hard", "smooth")]
        lines.append(f"| {r['family']} | {r['world']} | {r['graph']} | {r['zero']:.4f} | {r['hard']:.4f} | "
                     f"{r['smooth']:.4f} | {interval(r['gain'])} | {reset[0]} | {reset[1]} |")
    lines += ["", "The paired difference in discrete advantage between BioRegime and Iso was", "",
              "| Family | Test | Extra gain in BioRegime and 95% interval |", "|---|---|---|"]
    lines += [f"| {r['family']} | {r['graph']} | {interval(r['gain'])} |" for r in learned["interactions"]]
    lines += ["", "The smooth controller had lower mean cost in all four BioRegime comparisons. "
              "All four interaction intervals and all memory-reset intervals include zero. "
              "The experiment does not establish a benefit or rule one out. The shared rank "
              "calibration uses the current batch. Earlier messages can still inform E. The "
              "bit comparison is per step, without conditioning on past messages.", "",
              f"[Search plan](PERSISTENCE_PLAN.md) · [Seed results]({LINK}persistence_CELLS.json) · "
              f"[Checks]({LINK}persistence_VALIDITY.json)", "",
              "## D-return · Is a separate lookup necessary?", "",
              "Development estimates a price per use that would erase the gain from conditioning the choice "
              "on observed context. The held gain compares separate choices to one fixed choice. The last "
              "column compares separate choices to a single regression on estimated copying. Both arms "
              "receive the context mapping and the same terminal decision rule.", "",
              "| Contrast | Transfer | Exact gain | Development price | Held gain and 95% interval | Over regression |",
              "|---|---|---:|---:|---|---:|"]
    for r in restore["rows"]:
        lines.append(f"| {r['stage']} | {r['hold']} | {r['oracle']:.5f} | {r['forecast_price']:.5f} | "
                     f"{interval(r['sharing'])} | {r['formula']['mean']:.5f} |")
    lines += ["", "The regression matched the separate choices throughout. The exact benefit of "
              "context disappeared on removal and returned on restoration. Conditioning the choice "
              "does not require separate procedures here.", "",
              f"[Design](EXTENSIONS.md) · [Scores]({LINK}D-return_CELLS.json) · [Checks]({LINK}D-return_VALIDITY.json)", "",
              "## What did the equal-size decoder comparison cost?", "",
              "These timings cover the four-command and smooth split-study models only. Each batch has "
              "200 episodes of eight steps. Warm estimates use twelve repetitions after the first. "
              "The reported fit time covers the common candidate set. The final columns give microseconds "
              "per step including the fit spread over the stated number of uses. No speed claim follows.", "",
              "| Family | World | Rule | Bytes | Fit ms | Cold ms | Warm ms | p95 ms | 100 | 10,000 | 1,000,000 |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in profile:
        times = [r[key] * 1000 for key in ("fit_seconds", "cold_seconds", "warm_seconds", "p95_batch_seconds")]
        times += [r["amortized_seconds"][key] * 1e6 for key in ("100", "10000", "1000000")]
        times_text = " | ".join(f"{v:.3f}" for v in times)
        lines.append(f"| {r['family']} | {r['world']} | {r['rule']} | {r['coefficient_bytes']} | {times_text} |")
    lines += ["", "The full results preserve the individual layout estimates, block variation, "
              "residuals and failure records where measured. Shared operation counts and coefficient "
              "sizes do not certify equal latency. These are exploratory tests. No family-wide "
              "decision or estimate of the number of procedures follows.", ""]
    return "\n".join(lines).encode()


def prepared(families, stamp, pins):
    # Preserve the existing A/B/C rows. Add aggregate local rows, never a receipt.
    manifest = read(BASE / "manifest.json")
    assert manifest["release_class"] == "prepared"
    for p, entry in manifest["files"].items():
        if p.endswith(".jsonl") and entry["sha256"] != digest(p):
            raise ValueError("existing exchange payload changed")
    for target, letters in (("S", "EG"), ("T", "DEI")):
        path = BASE / f"to-{target}.jsonl"
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        known = {r["id"]:r for r in rows}
        assert len(known) == len(rows) and all(r["from"] == "G" and r["to"] == target for r in rows)
        assert set(known) >= set(["A-source", "B-swap"] + (["C-paid"] if target == "S" else []))

        def add(unit, consumer, outcome, metric, denom, rival, value, ci, n, limit):
            r = dict(schema="NS1.1", id=unit, revision=1, supersedes=None, consumer=consumer,
                     scope="fixture" if not ci else "held-out", status=families[unit[0]]["units"][unit],
                     population="simulated " + unit, cutoff="before the scored action", outcome=outcome,
                     metric=metric, unit=denom, direction="higher", estimate=value, interval=ci, n=n,
                     reason="paired crossed interval" if ci else "complete fixture enumeration",
                     rival=rival, limit=limit, action="verify only",
                     report=f"../../../versions/v35-search-and-control/{unit[0]}.md")
            r.update({"from":"G", "to":target})
            if unit in known:
                if known[unit] != r:
                    raise ValueError("revision conflict for " + unit)
            else:
                rows.append(r)
        for f in letters:
            z = families[f]
            if f == "D":
                x = next(r["contrast"] for r in z["contrasts"] if r["held"] == "topology")
                add("D-rate", "TP216–219", "extra discrete gain in BioRegime on topology",
                    "paired difference in cost saved", "per eight decisions", "smooth interpolation",
                    x["mean"], x["interval"], 200, "one bit per step, supplied scalar bottleneck")
            elif f == "E":
                x = z["temporal"]["clustered"]["paired"]
                add("E-end", "RELEASE" if target == "S" else "TP222",
                    "option minus recurrent payoff in clustered sequences", "payoff difference",
                    "per free decision", "recurrent belief", x["mean"], x["interval"], 200,
                    "eight steps per world, supplied binary memory rule, 0.002 per observation")
            elif f == "G":
                counts = [sum(r["before"]) - sum(r["after"]) for r in z["rules"]]
                add("G-rule", "RELEASE", "checks avoided after one uncertainty resolves",
                    "checks avoided", "per setting", "unchanged uncertainty", mean(counts), None,
                    len(counts), "supplied binary inspection rule")
            else:
                x = next(r["gain"] for r in z["rows"] if r["world"] == "World-BioRegime" and r["held"] == "topology")
                add("I-reader", "TP222", "inverse reader gain on next request in BioRegime topology",
                    "Brier score reduction", "per request", "direct history", x["mean"], x["interval"], 200,
                    "supplied emission law, synthetic population")
        data = b"".join(encode(r) for r in rows)
        assert data.startswith(path.read_bytes())
        write(path, data)
    files = [BASE / name for name in ("INDEX.md", "to-S.jsonl", "to-T.jsonl")]
    files += [DOC / f"{f}.md" for f in families]
    files += [DOC / n for n in ("THEORY_RETURN.md", "ROBUSTNESS.md", "REPRODUCTION.md")]
    files += [OUT / "CURRENT_STATUS.json", STORE / "SUMMARY.json"]
    files += sorted(OUT.glob("*_CELLS.json")) + sorted(OUT.glob("*_VALIDITY.json"))
    files += sorted(p for p in STORE.glob("*.json") if p.name != "SUMMARY.json")
    manifest.update(utc=stamp, source_and_operator_pins=pins,
                    files={p.as_posix():dict(bytes=p.stat().st_size, sha256=digest(p)) for p in files})
    write(BASE / "manifest.json", manifest)


def collect():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    priority()
    with slot(LOCAL):
        if not list((LOCAL / "cost").glob("*.json")):
            raise RuntimeError("combined filing requires the local charge record")
        bills = [read(p) for p in (LOCAL / "cost").glob("*.json")]
        assert all(r["state"] in ("complete", "failed") for r in bills)
        charges = ledger()
        families = {f:load(f)[0] for f in UNITS}
        q, diag, series, restore, selected, profile, learned = extensions()
        summary = summarize(series)
        independent = audit(families["A"], families["B"])
        pins = {}
        for proof in [*OUT.glob("*_VALIDITY.json"), *STORE.glob("*_VALIDITY.json")]:
            for path, h in read(proof)["source"].items():
                assert pins.setdefault(path, h) == h == digest(path)
        for name in ("audit_v35", "diagnose_v35_rate", "resume_v35_layouts", "return_v35"):
            path = "runners/" + name + ".py"
            pins[path] = digest(path)
        write(STORE / "SUMMARY.json", dict(layouts=summary, independent=independent, holds=list(q["held"]),
              verified_layouts=list(series), selected_rate_error=selected["max_rate_error"],
              direct_rate=learned["bits"], sources=pins))
        write(DOC / "ROBUSTNESS.md", tables(q, diag, summary, restore, selected, profile, learned))
        for f in ("D", "E"):
            path = DOC / (f + ".md")
            text = path.read_text(encoding="utf-8")
            text = text.replace("The source-independence removal and restoration test is still open.",
                                "The follow-up tests source removal and restoration separately.")
            if "(ROBUSTNESS.md)" not in text:
                text = text.replace("## Evidence", "The [follow-up comparisons](ROBUSTNESS.md) include "
                                    "new layouts, selected command counts and direct policy search.\n\n## Evidence")
            write(path, text.encode())
        status = read(OUT / "CURRENT_STATUS.json")
        assert status["base"] == read(BASE / "manifest.json")["registration_base"]
        for family in families.values():
            status["units"].update(family["units"])
        status["units"].update(restore["units"])
        assert set(status["units"]) == set(IDS) and status["units"]["I-names"].startswith("sealed")
        assert all("awaiting" not in s for s in status["units"].values())
        stamp = now()
        status.update(as_of_utc=stamp, charged_cpu_seconds=charges, charged_cpu_hours=sum(charges.values())/3600,
                      phase="verified opening", complete_campaign=False, active_worker=False,
                      verified_extensions=[*q["verified"], "selection", "persistence"], held_pilots=list(q["held"]),
                      ready=[], failed_attempts=sum(v["state"] == "failed" for v in bills),
                      follow_up="Discovery lock and name probes remain separate. No qualified queue left.",
                      remaining_inventory="No immediate runnable jobs. See extensions/QUEUE.json for the layout endpoint.",
                      independent_AB=independent, transfer="prepared locally, no delivery or receipt",
                      useful_win_claims=[], mechanism_count="unresolved")
        write(OUT / "CURRENT_STATUS.json", (json.dumps(status, indent=2, ensure_ascii=False) + "\n").encode())
        prepared(families, stamp, pins)
        print("verified", len(families), "families and", len(status["verified_extensions"]), "extensions,",
              len(q["held"]), "pilot holds, charged CPU-hours", round(status["charged_cpu_hours"], 6))
        print(independent)


if __name__ == "__main__":
    collect()
