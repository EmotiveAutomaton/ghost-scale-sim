"""Rebuild each opening estimate and alternative comparisons from public block means."""
from runners.run_v36 import BASE, priority
from ghostscale.validation.soundingline.v36.protocol import read,save,sha,encode


def rebuild(letter,group,blocks,left="candidate",right="rival"):
    from ghostscale.validation.soundingline.v36.stats import summarize
    from ghostscale.validation.soundingline.v36.protocol import TRANSFERS,PANELS
    variant,stage=group.rsplit("-",1)
    _,b,n=PANELS[stage]
    payloads=[]
    for unit in blocks:
        if [(r["transfer"],r["block"],r["n"]) for r in unit["rows"]] != [
                (tr,j,n) for tr in TRANSFERS for j in range(b)]:
            raise ValueError("denominator or block identity")
        rows=[dict(means=dict(candidate=r["means"][left],rival=r["means"][right])) for r in unit["rows"]]
        payloads.append(dict(family=letter,stage=stage,rep=unit["seed"],rows=rows))
    return summarize(payloads)


def verify(folder):
    comparisons={}
    roster=read(folder/"MODEL_MANIFEST.json")
    count=0
    for f in "ABCDEFGHIJ":
        cells=folder/f"{f}_CELLS.json"
        check=read(folder/f"{f}_VALIDITY.json")
        assert check["cells"]==sha(cells)
        for group,data in read(cells).items():
            variant,stage=group.rsplit("-",1)
            for b in data["blocks"]:
                key=f'{f}-{variant}-{stage}-{b["seed"]:02d}'
                if key not in roster or roster[key]["n"]!=sum(row["n"] for row in b["rows"]):
                    raise ValueError("manifest mismatch")
            if encode(rebuild(f,group,data["blocks"]))!=encode(data["summary"]):
                raise ValueError("cannot rebuild "+f+group)
            count+=1
            if group!="core-primary":
                continue
            pairs={"A":[("candidate","lookup"),("candidate","unrestricted"),("candidate","affine3"),
                         ("candidate","disable"),("disable","other")],
                   "D":[("pin","direct")],"G":[("evade","scratch")],"H":[("limited","rival")]}
            for left,right in pairs.get(f,[]):
                comparisons[f+"-"+left+"-vs-"+right]=rebuild(f,group,data["blocks"],left,right)
    return count,comparisons


if __name__=="__main__":
    priority()
    folder=BASE/"results/v36"
    n,comparisons=verify(folder)
    save(folder/"DIAGNOSTICS.json",comparisons)
    print(n,"group summaries reproduced")
    for key,record in comparisons.items():
        print(key,[(round(float(x["gain"]),4),[round(float(v),4) for v in x["ci95"]]) for x in record.values()])
