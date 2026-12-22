"""This is a demonstration in a made world, not evidence about people."""
import copy
import pytest
from runners.file_v37 import c_counts, c_table


def examples():
    tables=[]
    for w in ("own","crowd","smooth","none"):
        n = 0 if w in ("none","smooth") else 8
        stats = {name:dict(n=n,mean=.1 if n else None)
                 for name in ("entry_entropy","fragile_stay","handover")}
        tables.append(dict(cell=dict(world=w,noise=1.,length=80,stride=1), n=20,
                           counts=dict(modes=dict(positive=n,available=20),
                                       crowd=dict(positive=n//4,available=n)),
                           detail=dict(stats,mean_gain=[.1,.1])))
    return tables


def test_conditioning():
    sample = examples()
    table, summaries = c_table(sample)
    assert table[-1].endswith("|8/20|8/20|0/20|0/20|6/8|2/8|")
    assert len(summaries)==4 and "0.1000 (8)" in summaries[2]
    for t in sample:
        t["counts"]["crowd"]=dict(positive=0,available=0)
        t["detail"]["handover"]=dict(n=0,mean=None)
        assert c_counts(t)["correct"] is None
    assert c_table(sample)[0][-1].endswith("|—|—|")


def test_missing_and_impossible():
    sample=examples()
    with pytest.raises(ValueError):
        c_table(sample[:-1])
    with pytest.raises(ValueError):
        c_table(sample+[copy.deepcopy(sample[0])])
    row=sample[0]
    row["counts"]["modes"]["positive"]=7
    with pytest.raises(ValueError):
        c_counts(row)
