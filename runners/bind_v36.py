"""Prepare an immutable local NS1.2 inventory. This has no transport operation."""
from pathlib import Path
import json
import datetime
from ghostscale.validation.soundingline.v36.protocol import CAVEAT,PACKET,PARENT,encode,save,sha,read

BASE=Path(__file__).resolve().parents[1]
DEST=BASE/"docs/exchange/NS1/G/dec19c/01-bind"
REGISTRATION="d72c0069858ba8ec1094a2b947ea42ee86bf9285"


def validate_inventory(folder):
    manifest=read(folder/"manifest.json")
    if sorted(manifest["files"])!=["INDEX.md","to-S.jsonl","to-T.jsonl"]:
        raise ValueError("unsafe path or incomplete leaf")
    seen={}
    for name,info in manifest["files"].items():
        f=folder/name
        if f.is_symlink() or sha(f)!=info["sha256"] or f.stat().st_size!=info["bytes"]:
            raise ValueError("wrong hash or file")
        if name.endswith("jsonl"):
            lines=f.read_bytes().splitlines()
            if len(lines)!=info["count"]:
                raise ValueError("wrong count")
            for line in lines:
                row=json.loads(line)
                if (row["from"]!="G" or row["to"]!=name[3] or row["report"]!="INDEX.md"
                    or row["schema"]!="NS1.2" or row["revision"]!=1 or encode(row)!=line):
                    raise ValueError("malformed row")
                key=tuple(row[k] for k in ("from","to","id","revision"))
                if seen.setdefault(key,line)!=line:
                    raise ValueError("duplicate conflict")
    return seen


def prepare(folder=DEST):
    if folder.exists():
        return validate_inventory(folder)
    folder.mkdir(parents=True)
    source=BASE/"results/v36/FIXTURES.json"
    result=read(source)
    gains=result["controls"]["REVISION_1"]
    if any(abs(x-y)>1e-10 for x,y in zip(gains,result["independent"]["revision"],strict=True)):
        raise ValueError("independent reconstruction")
    index=[CAVEAT,"","# NS1.2 · Ghost Scale · opening inventory","",
      "Prepared locally. No receipt or use is implied. The packet parent is the source anchor. The leaf manifest binds the local operator and evidence before external release.","",
      "A writer has requested a warmer refusal. Two balanced possible futures share that instruction. Choosing the best forecast after one cue saves −.05, .10 and .35 loss units at reliabilities .50, .65 and .90 after a .05 fee. An outside reminder cannot change the request. A verified revision can replace it and undo restores the prior state. A denied action and zero movement stay available.","",
      "All four binary response rules are enumerated. There is no sampled population. The two files contain the same checks for different readers. Do not pool them. Other measurements await complete frozen groups and independent verification. No sibling data were required. G-V36-SCREEN-1 is described separately in the [opening return](../../../../../versions/v36-paragons-and-overlays/THEORY_RETURN.md)."]
    (folder/"INDEX.md").write_text("\n".join(index)+"\n",encoding="utf-8",newline="\n")
    for recipient in ("S","T"):
        with (folder/f"to-{recipient}.jsonl").open("wb") as handle:
            for q,value in zip((50,65,90),gains,strict=True):
                row=dict(schema="NS1.2",to=recipient,id=f"REVISION-1-q{q}",revision=1,supersedes=None,
                    consumer="REVISION-1",scope="fixture",status="check",population="balanced binary futures",
                    cutoff=f"after one cue of reliability {q/100:.2f}",outcome="net reduction in forecast loss",
                    metric="expected gain",unit="loss per decision",direction="higher",estimate=value,
                    interval=None,n=None,reason="exact enumeration",rival="best forecast without a cue",
                    limit="known current request and balanced later reversal",action="verify only",
                    report="INDEX.md",target="later reversal",horizon="one subsequent decision",
                    availability="current instruction and one noisy cue",gain_sign="rival loss minus candidate loss",
                    cost=dict(cue=.05,charged=True))
                row["from"]="G"
                handle.write(encode(row)+b"\n")
    files={k.name:dict(bytes=k.stat().st_size,sha256=sha(k),count=3 if k.suffix==".jsonl" else 1)
           for k in folder.iterdir()}
    save(folder/"manifest.json",dict(schema="NS1.2",sender="G",created_utc=datetime.datetime.now(
        datetime.timezone.utc).isoformat(),source_parent=PARENT,registration_commit=REGISTRATION,
        packet=PACKET,release_class="prepared",
        operator=sha(BASE/"ghostscale/validation/soundingline/v36/fixtures.py"),
        independent=sha(BASE/"runners/check_v36.py"),source=sha(source),
        seed="exact enumeration",split_version="V36 fixture",files=files))
    return validate_inventory(folder)


if __name__=="__main__":
    print(len(prepare()),"locally prepared exact checks")
