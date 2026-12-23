"""This is a demonstration in a made world, not evidence about people."""
import copy
import re
import numpy as np
import pytest
from runners import file_v37_follow as filing, file_v37_g as fg, run_v37 as q
from ghostscale.validation.soundingline.v37 import a2_repair as j, a_follow as af
from ghostscale.validation.soundingline.v37.base import DOC, OUT, ROOT, CAVEAT, read, sha


def test_g_reconstruction_and_leaf():
    data,proof=fg.evidence()
    assert (DOC/"G.md").read_bytes()==fg.page(data,proof)
    leaf=fg.validate_inventory(fg.LEAF)
    for to in ("S","T"):
        rows=list(fg.rows(to,data))
        assert len(rows)==960
        assert all(leaf["G",to,r["id"],1]==fg.encode(r) for r in rows)
    assert all(row["scope"]=="synthetic" for row in rows)


def test_paired_floor_and_reports():
    check=read(OUT/"G_FLOOR_FOLLOW_AUDIT.json")
    plan=read(OUT/"plans/G_FLOOR.json")
    key=plan.pop("identity")
    q.check(plan,key,ROOT)
    assert check["registration"]==key and len(plan["keys"])==480
    prior=sha(OUT/"G_REPAIR_AUDIT.json")
    for name,n in (("pilot",40),("primary",200)):
        f=OUT/f"G_FLOOR_{name.upper()}.json"
        page=read(f)
        assert page["admission"]==dict(id=key,n=n,stage=name,prior=prior)
        assert check["stages"][name]["sha"]==sha(f)
        prior=sha(f)
    assert page["outcome"]["gate"]
    text=(DOC/"G_FLOOR.md").read_text(encoding="utf-8")
    for k,label in (("none","Nothing"),("node","Level only"),("arrow","Slope only")):
        row=page["outcome"]["table"][k]
        assert row["clipped"]-row["uncensored"]==row["gained"]-row["lost"]
        assert f"|{label}|{row['uncensored']}|{row['clipped']}|{row['gained']}|{row['lost']}|" in text


def test_all_current_claims_and_links():
    claims=[v for v in read(ROOT/"docs/theory/CLAIMS.json")["claims"] if v["id"].startswith("G-V37-")]
    assert len({c["id"] for c in claims})==len(claims)
    assert {"G-V37-G-1","G-V37-G-2"}.issubset({c["id"] for c in claims})
    for c in claims:
        src=ROOT/c["source_file"]
        assert sha(src)==c["source_sha256"]
        if c["id"] in ("G-V37-G-1","G-V37-G-2","G-V37-A-2","G-V37-A-3"):
            assert c["allowed_wording"] in src.read_text(encoding="utf-8").splitlines()[c["source_line"]-1]
            for f in ("FINDINGS.md","docs/theory/READING_INTENT.md","docs/exchange/README.md","README.md"):
                assert c["allowed_wording"] in (ROOT/f).read_text(encoding="utf-8")
    for f in DOC.glob("*.md"):
        text=f.read_text(encoding="utf-8")
        assert text.lstrip("> ").startswith(CAVEAT)
        for link in re.findall(r"\]\(([^)]*)\)",text):
            if not link.startswith(("http:", "https:","#")):
                assert (DOC/link.split("#")[0]).exists(),(f.name,link)


def test_new_plan_and_initial_controls():
    plan=read(OUT/"plans/A2_REPAIR.json")
    q.check(plan,plan.pop("identity"),ROOT)
    prior=read(OUT/"plans/G_FLOOR.json")
    assert plan["prior"]==prior["prior"]+len(prior["keys"])
    assert set(plan["keys"]).isdisjoint(prior["keys"])
    initial=read(OUT/"continuation/A2/primary.json")
    proof=read(OUT/"A2_FOLLOW_AUDIT.json")
    assert proof["stages"]["primary"]["sha"]==sha(OUT/"continuation/A2/primary.json")
    assert sum(abs(x)>.02 for g in initial["outcome"]["table"]["0"]["gains"] for x in g["estimate"])==3
    for f,n in (("A3_IO",236),("CONTINUATION_IO",31)):
        event=read(OUT/(f+".json"))
        assert event["verified_pairs"]==event["recorded"]+1==n
        assert event["parent"]==plan["parent"]


def test_probe_grid_and_broken_filing():
    KEYS=filing.KEYS
    KEYS.clear()
    grid=[]
    for transfer in ("graph","roles"):
        original={}
        fixed={}
        for k in ("0","2","3","4","6","8"):
            for side in ("shared","private"):
                original[k+"-"+side]=np.ones((4,4,7))
                fixed[k+"-"+side]=np.ones((4,4,8))
        grid.append((dict(transfer=transfer,namespace=808402,life=65),original,fixed))
    obj=j.outcome("screen",grid)
    filing.validate_probe(obj)
    assert obj["gate"] and obj["common_gate"]
    damaged=copy.deepcopy(obj)
    damaged["common"]["4"]["shared"][0]["matched"]=af.PREFIX[-1]
    with pytest.raises(ValueError):
        filing.validate_probe(damaged)
    KEYS.clear()


def test_a_and_e_reports_against_audits():
    from runners import bind_v37_a as annex
    audit=read(OUT/"E_AUDIT.json")
    e_text=(DOC/"E_INITIAL.md").read_text(encoding="utf-8")
    assert len(audit["gates"]["failures"])==28
    for item in audit["gates"]["failures"]:
        n=item["available"]
        row,=[s for s in e_text.splitlines() if s.startswith(f"|{item['index']}|{item['world']}|")]
        assert row.endswith(f"|{n}|{200-n}|{item['positive']}|")
    for name,build in (("A2",filing.a2_page),("A3",filing.a3_page)):
        text=(DOC/(name+".md")).read_text(encoding="utf-8")
        assert text=="\n".join(build()).rstrip()+"\n"
    source,proof=annex.evidence()
    inventory=annex.validate_inventory(annex.LEAF)
    assert read(annex.LEAF/"manifest.json")["A"]==proof
    for to in ("T","S"):
        rows=list(annex.rows(to,source))
        assert len(rows)==len(set(v["id"] for v in rows))==138
        assert all(v["scope"]=="synthetic" and v["cost"]["wave_cpu_seconds"]>0 and
                   inventory["G",to,v["id"],1]==annex.encode(v) for v in rows)


def test_coverage_and_reserve():
    state=(DOC/"STATUS.md").read_text(encoding="utf-8")
    grid=[line.split("|")[1:3] for line in state.splitlines()
          if re.match(r"^\|[A-Z][0-9]\|",line)]
    assert len(grid)==len(dict(grid))==32
    assert all(s in ("landed","running","runnable","blocked","INSTRUMENT FAILED") for u,s in grid)
    reserve=state.split("## Ordered reserve")[1].split("## ")[0]
    assert len([s for s in reserve.splitlines() if re.match(r"^\|[A-Z][0-9] ",s)])==9
    assert all(dict(grid)[u]=="landed" for u in ("G1","G2","A2","A3"))
    plan=read(OUT/"plans/CONTINUATION.json")
    q.check(plan,plan.pop("identity"),ROOT)
    for name in ("G_FLOOR","A2_REPAIR","A3_ALIGNMENT"):
        post=read(OUT/f"plans/{name}.json")
        q.check(post,post.pop("identity"),ROOT)
    assert set(plan["plans"])==set(filing.p.UNITS)


def test_alignment_report():
    obj=read(OUT/"A3_ALIGNMENT_PRIMARY.json")["outcome"]
    receipt=read(OUT/"A3_ALIGNMENT_AUDIT.json")
    assert receipt["stages"]["primary"]["sha"]==sha(OUT/"A3_ALIGNMENT_PRIMARY.json")
    assert [receipt["stages"][s]["pairs"] for s in ("pilot","screen","primary")]==[80,8,32]
    table=(DOC/"A3_ALIGNMENT.md").read_text(encoding="utf-8")
    xy={(r["target"],r["reader"]):np.asarray(r["gain"]["estimate"]) for r in obj["rows"]}
    effect=(xy["0",0]+xy["45",45]-xy["0",45]-xy["45",0])/2
    np.testing.assert_allclose(obj["alignment"]["estimate"],effect,rtol=0,atol=1e-10)
    for j in (0,1):
        for x in (obj["alignment"],obj["smooth_turn"],*(v["gain"] for v in obj["rows"])):
            assert filing.interval(x,j) in table
    row,=[v for v in read(ROOT/"docs/theory/CLAIMS.json")["claims"] if v["id"]=="G-V37-ALIGN-1"]
    assert row["allowed_wording"] in table.splitlines()[row["source_line"]-1]
