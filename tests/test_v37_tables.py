"""This is a demonstration in a made world, not evidence about people."""
import pytest

from runners import tables_v37 as m
from ghostscale.validation.soundingline.v37.base import CAVEAT, OUT, read


def test_descriptive_cut():
    row=lambda k,n:dict(positive=k,available=n)
    assert m.minimum([(.25,row(159,200)),(.5,row(160,200)),(1.,row(158,200))],200)==.5
    assert m.minimum([(.1,row(16,19)),(.25,row(15,20))],20) is None
    with pytest.raises(ValueError):
        m.minimum([(.1,row(15,20)),(.1,row(16,20))],20)


def test_planned_tables(monkeypatch):
    def sample(wave):
        plan=read(OUT/"plans"/(wave+".json"))
        rows=[]
        for cell,n in plan["cells"]:
            if wave=="E":
                keys=("shift","omitted","band","common","direct","direct_common","style")
                counts={k:dict(positive=0,available=200) for k in keys}
            else:
                counts={m+"_"+k:dict(positive=0,available=20 if m=="ceiling" and n==40 else n)
                        for m in ("simple","ceiling") for k in ("current","lagged","specific")}
            rows.append(dict(cell=cell,counts=counts,n=n))
        return dict(tables=rows,panels=plan["panels"])
    monkeypatch.setattr(m,"checked",sample)
    monkeypatch.setattr(m,"proof",lambda x:"fixture")
    e=m.incidents()
    g=m.diary(True)
    assert e[0]==g[0]==CAVEAT
    assert sum(x.startswith("|") for x in e)==954+108+4
    assert sum(x.startswith("|") for x in g)==16+36+4
