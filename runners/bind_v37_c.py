"""This is a demonstration in a made world, not evidence about people."""
from runners.bind_v36 import validate_inventory
from runners.file_v37 import audited, c_counts
from ghostscale.validation.soundingline.v37.base import (
    DOC, OUT, PACKET, ROOT, encode, read, require, save, sha, utc)

LEAF = ROOT/"docs/exchange/NS1/G/dec21a/01-bind"
CLAIM="G-V37-C-1"
REPORT="At noise 1 with 80 readings spaced 40 steps apart, the reader detected modes in all 40 planted panels and none of 40 controls. It called every detected panel crowd, including all 20 own panels."


def rows(recipient, sources):
    for wave in ("C1","C2"):
        obj=sources[wave]
        for i,t in enumerate(obj["tables"]):
            values=c_counts(t)
            c=t["cell"]
            world=c["world"]
            cutoff=f"{c['length']} readings, stride {c['stride']}, noise {c['noise']}"
            row=dict(schema="NS1.2",to=recipient,revision=1,supersedes=None,
                     consumer="PREEMPT" if recipient=="S" else "method tournament",
                     scope="synthetic",status="DESCRIPTIVE ONLY",
                     population=world+" panels of 500 generated sequences",
                     cutoff=cutoff,outcome="mode detection",metric="panels called",
                     unit="panels",direction="higher",estimate=values["detected"],interval=None,
                     n=t["n"],reason="Count on a fixed roster using paired held-sequence intervals.",
                     rival="smooth autoregression and static mixture",
                     limit="No recovery pass mark. Smooth and independent worlds count false calls.",
                     action="Compare sampling grain with the mode duration.",
                     report="INDEX.md",target="detectable modes",horizon=cutoff,
                     availability="400 fit sequences and 100 held sequences in each panel",
                     gain_sign="switch minus rival predictive density",
                     cost=dict(charged=True,includes_replay=True,shared_wave=wave,
                               wave_cpu_seconds=obj["worker_cpu"]))
            row["from"]="G"
            tag=f"{CLAIM}-{wave}-{i:03d}"
            yield dict(row,id=tag+"-detect")
            if recipient=="T" and world in ("own","crowd"):
                yield dict(row,id=tag+"-ending",consumer="take-over table",target="mode ending",
                           outcome="correctly classified endings",metric="correct conditional panels",
                           estimate=values["correct"],n=values["eligible"],features=values["stats"],
                           gain_sign="higher handover share calls crowd",rival="other ending rule",
                           limit="Conditional on detection and a usable handover. Missing is not zero.",
                           action="Read entry entropy, fragile stay and handover with their denominators.")


def main():
    old=validate_inventory(LEAF)
    manifest=read(LEAF/"manifest.json")
    require(manifest["packet"]==PACKET and len(old)==4 and
            all(k[2].startswith("G-V37-Z-") for k in old), "unexpected leaf state")
    data={k:audited(k) for k in ("C1","C2")}
    require(all(x["gates"]["passed"] for x in data.values()), "C gates")
    prep=LEAF.parent/".c-prepared"
    prep.mkdir()
    index=(LEAF/"INDEX.md").read_text(encoding="utf-8").replace(
        "C, E and G will add their own rows once verified.","E and G will add their rows once verified.")
    index+=("\n[**"+CLAIM+" · detection and classification**](../../../../../versions/"
            "v37-made-world-calibrations/C.md). "+REPORT+
            " The two rosters are separate. Each reader receives 148 mode counts. "
            "T also receives 74 conditional records with feature means and support, in order of "
            "entry entropy, fragile stay difference and handover share. Costs apply once per wave.\n")
    (prep/"INDEX.md").write_text(index,encoding="utf-8",newline="\n")
    for recipient,n in (("S",148),("T",222)):
        name="to-"+recipient+".jsonl"
        extra=list(rows(recipient,data))
        require(len(set(r["id"] for r in extra))==n==len(extra),"row roster")
        (prep/name).write_bytes((LEAF/name).read_bytes()+b"".join(encode(r)+b"\n" for r in extra))
    manifest.update(updated_utc=utc(),C=dict(registration="29a01e5201",report=sha(DOC/"C.md"),
        operator=sha(ROOT/"ghostscale/validation/soundingline/v37/c.py"),
        audit=sha(ROOT/"runners/audit_v37.py"),sources={k:sha(OUT/(k+"_AUDIT.json")) for k in data}))
    for name in manifest["files"]:
        f=prep/name
        manifest["files"][name]=dict(sha256=sha(f),bytes=f.stat().st_size,
                count=len(f.read_bytes().splitlines()) if name.endswith(".jsonl") else 1)
    save(prep/"manifest.json",manifest)
    full=validate_inventory(prep)
    require(len(full)==374 and all(full[k]==v for k,v in old.items()),"original rows")
    for name in (*manifest["files"],"manifest.json"):
        (prep/name).replace(LEAF/name)
    prep.rmdir()
    require(validate_inventory(LEAF)==full,"prepared inventory")
    print("Verified",len(full),"rows, including",len(old),"unchanged Z rows")


if __name__=="__main__":
    main()
