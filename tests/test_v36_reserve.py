"""Reserve admission and release checks on deliberately small excluded inputs."""
from pathlib import Path
import copy
import pytest
import numpy as np

from ghostscale.validation.soundingline.v36.protocol import save,read,encode,digest
from ghostscale.validation.soundingline.v36.reserve import structural_panel,refit,overlay_panel
from runners.reserve_v36 import roster,collect,reconstruct,compress,decompress
from runners.bind_v36 import prepare,validate_inventory


def test_immutable_exchange(tmp_path):
    leaf=tmp_path/"leaf"
    expected=prepare(leaf)
    assert len(expected)==6 and prepare(leaf)==expected
    f=leaf/"to-T.jsonl"
    f.write_bytes(f.read_bytes()+b"{}\n")
    with pytest.raises(ValueError):
        validate_inventory(leaf)


def test_bank_qualifiers():
    rows=list(roster("x","primary"))
    assert len({j["id"] for j in rows})==len(rows)==1536
    assert len(list(roster("x","pilot")))==7
    assert all(j["blocks"]==16 and j["n"]==50 for j in rows)


def test_public_block_reconstruction():
    from runners.run_v36 import BASE
    from runners.contrast_v36 import verify
    from ghostscale.validation.soundingline.v36.protocol import sha
    folder=BASE/"results/v36"
    count,diagnostics=verify(folder)
    assert count>=18
    assert encode(diagnostics)==encode(read(folder/"DIAGNOSTICS.json"))
    assert read(folder/"J_VALIDITY.json")["stage"]=="SEALED"
    for claim in read(BASE/"docs/theory/CLAIMS.json")["claims"]:
        if claim["id"] in ("G-V36-SCREEN-1","G-V36-CORE-1"):
            assert sha(BASE/claim["source_file"])==claim["source_sha256"]
    data=read(folder/"SCENE.json")
    for arm in data["trajectories"].values():
        assert arm["ordinary"]["series"][:2]==arm["obscured"]["series"][:2]


def test_reserve_replay_and_lesion(tmp_path):
    j=next(x for x in roster("x","pilot") if x["group"]=="R6-A")
    j["levels"]=[3,4]
    def stop(k):
        if k==1:
            raise InterruptedError
    with pytest.raises(InterruptedError):
        collect(j,tmp_path,tmp_path/"fit",stop)
    collect(j,tmp_path,tmp_path/"fit")
    collect(j,tmp_path,tmp_path/"replay")
    assert reconstruct(j,tmp_path)["worlds"]==80
    file=tmp_path/"fit/panel.z"
    result=decompress(file)
    data=result["rows"][0]["traces"]
    assert data["rotation1-intact"]==data["rotation1-restore"]
    assert data["rotation0-intact"]!=data["rotation0-remove"]
    data["rotation0-intact"][0][0]+=1.
    for phase in ("fit","replay"):
        compress(tmp_path/phase/"panel.z",result)
    with pytest.raises(ValueError):
        reconstruct(j,tmp_path)


def test_no_omission_and_affordances():
    j=next(x for x in roster("x","pilot") if x["group"]=="R2-C")
    j["levels"]=[20,.11,0.]
    result=overlay_panel(j,dict(alpha=.2,temp=.035,salience=.7),"graph",0,12)
    assert all(not row[5].any() for row in result.values())
    j["levels"]=[20,.11,.20]
    practice=overlay_panel(j,dict(alpha=.2,temp=.035,salience=.7),"graph",0,12)
    assert practice["repeated-d0-surprise"][5].mean()>practice["first-d0-surprise"][5].mean()
