"""This is a demonstration in a made world, not evidence about people."""
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import defaultdict
import json
from . import runtime as rt
from .design import (OUT,DOC,LEAF,CAVEAT,EXACT,ORDER,CORE,RESERVE,SPECIAL,PACKET,encode,
                     read,sha,seal,digest,require)
from .runtime import page,once

QUESTIONS={
    "P":"Can joint censored choice and state updates distinguish static weights from rotated arrows?",
    "M":"Which veto-safe gains survive public pressure and a private clarification?",
    "R":"Where do immediate endorsement, calm resolution and 60-step payoff disagree?",
    "S":"When can a shared template or surprise-driven widening save control cost?"}
CONSTANTS={
    "P":"1,400 people. Five traits. Three choices. Reliability .70 or .85. The 280 held people never enter fitting.",
    "M":"50 independent rooms. Six rounds. Four issue weights 6, 5, 4, 3. Pressure 0, .75, 1.5, 3.",
    "R":"200 independent paired lives. Horizon 60. Title fee .04. Stress must drop below .1.",
    "S":"16 fits crossed with 16 blocks of 50 worlds. Two transfers. Four slots. Eight decisions."}
BUILT={
    "P":"Censoring erases observations and the reader knows the candidate forms. Selection and proxy errors can remain.",
    "M":"Only pledged units can move. Every calm veto cancels the allocation. Pressure can suppress dissent.",
    "R":"The posterior map, friction charges and response rates are assigned. The point .45 is a knot in the likelihood ratio.",
    "S":"Four slots, .75 overlap, parent sharing and the reversal are imposed. The unlimited arm shares the training tape."}
READS={"P":("W16-PERSON","PersonProfile"),"M":("W16-ROOM","TP249"),
       "R":("W16-REPAIR","TP247 and TP248"),"S":("transfer calibration","candidate highlighting")}
REPAIR={"P":"Use the reliability, correlation and observed expertise conditional score.",
        "M":"Lower the public delay flag from .35 to .20 before a structured check.",
        "R":"Stratify the independent corner calculation in calm-score order.",
        "S":"Reconstruct overlap from the Gram matrix and use a single inverse probability draw."}
ANCHORS=(("M1-empirical-anchor","Sounding Line W16-ROOM-bind"),
         ("P1-empirical-anchor","Sounding Line W16-PERSON-bind"),
         ("R1-empirical-anchor","ToMpathy TP247-bind and TP248-bind"))


def status(token,book,unit=None,stage=None,attempt=0,waiting=False):
    rows=[CAVEAT,"","# V38 unit status","",f"Registration `{token}`.","",
          "Waiting for V37 to release both slots." if waiting else "The queue admits one stage at a time.",
          "","| Unit | State | Owner or dependency |","|---|---|---|"]
    previous="V37 verified release"
    for k in EXACT+ORDER:
        if k in book:
            b=book[k]
            state="landed" if not b.get("held_by") else "blocked"
            detail=b.get("held_by",b["warrant"])
            if b.get("exact"):
                detail="exact check only"
        elif k==unit:
            state,detail="running",f"V38 {stage} attempt {attempt}"
        elif not waiting and previous in book:
            state,detail="runnable","V38 supervisor"
        else:
            state,detail="blocked",previous
        rows.append(f"| {k} | {state} | {detail} |")
        previous=k
    rows.extend(f"| {k} | blocked | {owner} public aggregate |" for k,owner in ANCHORS)
    rows.extend(["","Conditional anchors require the named public rows. They are outside the autonomous roster."])
    page(DOC/"STATUS.md","\n".join(rows))


def diagnose(unit,a,gate):
    details=encode(gate["failures"]).decode()
    body=[CAVEAT,"",f"# {unit} instrument check","",f"Attempt {a} had {len(gate['failures'])} exceptions.",
          "",REPAIR[unit[0]] if not a else "The fresh attempt exhausted the one repair. INSTRUMENT FAILED.",
          "","The complete counts follow.","","```json",details,"```"]
    page(OUT/unit/str(a)/"DIAGNOSIS.md","\n".join(body))
    page(OUT/(unit+"_DIAGNOSIS.md"),"\n".join(body))


def stage(item,split="primary"):
    path=OUT/item["unit"]/str(item["attempt"])/(split+".json")
    if split=="primary":
        require(item["result"]==sha(path),"changed result")
    record=read(path)
    require(record["verified"] and record["plan"]==item["plan"],"not certified")
    return record


def boundaries(unit,rows):
    group=defaultdict(list)
    if unit in ("P2",RESERVE[0]):
        for t in rows:
            c=t["cell"]
            if c["world"]=="arrows":
                for k,count in enumerate(t["arrows"]):
                    key=c["r"],c["logged"],c["dose"],k
                    group[key].append((c["steps"],count*5>=4*t["n"],t["ki_arrows"][k]*5>=4*t["n"]))
        return [dict(reliability=r,logged=b,dose=v,trait=k,
                     first_80=min((j for j,hit,_ in x if hit),default=None),
                     first_ki=min((j for j,_,hit in x if hit),default=None))
                for (r,b,v,k),x in group.items()]
    if unit=="M2" or unit==RESERVE[1]:
        for t in rows:
            c=t["cell"]
            if c["world"]=="mixed" and t["honest"] is not None and t["partisan"] is not None:
                key=c["n"],c["memory"],c["c"]
                group[key].append((c["honest"]/c["n"],t["honest"]-t["partisan"]))
        out=[]
        for key,items in group.items():
            v=sorted(items)
            out.append(dict(n=key[0],memory=key[1],pressure=key[2],advantage=v,
                       stable_share=next((x for i,(x,y) in enumerate(v)
                                          if min(a[1] for a in v[i:])>=0),None)))
        return out
    if unit=="R1" or unit==RESERVE[2]:
        for t in rows:
            c=t["cell"]
            if c["world"]=="conflict":
                x=t["exact"]
                key=c["half"],c["q"],c["pi"],c["moral"],c["fee"]
                others=[j for j in range(len(x)) if j!=5]
                ok=x[5][0]>=.75*x[3][0] and all(x[5][i]>max(x[j][i] for j in others) for i in (1,2))
                group[key].append((c["alpha"],ok))
        return [dict(grid=k,title_both=x) for k,x in group.items()]
    if unit=="R2":
        curve=[]
        for t in rows:
            a,b,c=t["exact"][:3]
            curve.append(dict(q=t["cell"]["q"],rage=b[5]-a[5],exit=b[3]-a[3],
                              structural_rage=c[5]-a[5],structural_exit=c[3]-a[3]))
        return dict(curve=curve,first_both=next((z["q"] for z in curve if z["rage"]>0 and z["exit"]>0),None))
    if unit=="R3":
        return [dict(cell=t["cell"],winning_menu=[t["arms"][k] for k in t["winner"]]) for t in rows]
    return []


def choose(unit,t):
    c=t["cell"]
    a=t["contrast"]
    if unit[0]=="P":
        index=(0,)
        label="Model B minus A log likelihood per held person"
        units="nats"
    elif unit[0]=="M":
        index=(0,)
        label="Collective minus public surplus / room baseline"
        units="share"
    elif unit[0]=="R":
        j=0 if c["world"] in ("crossover","menu") else 3
        index=(j,2)
        label=("Hollow minus neutral" if c["world"]=="crossover" else
               "Two options minus single") + " life payoff"
        units="points"
    else:
        a=t["paired"]
        index=(0,1 if c.get("k") in (3,4) else 0)
        label=("Graph retrieval advantage" if unit=="S1" else "Graph gain net of 85 percent of gap")
        units="relative loss" if unit=="S1" else "loss"
    def take(x):
        for k in index:
            x=x[k]
        return float(x)
    return label,units,[take(a[k]) for k in ("estimate","low","high")]


def row(unit,to,item,i,t,cpu):
    label,units,(value,lo,hi)=choose(unit,t)
    return {"schema":"NS1.2","from":"G","to":to,"id":f"G-V38-{unit}-{i:04d}",
            "revision":1,"supersedes":None,"scope":"synthetic","status":item["warrant"],
            "population":encode(t["cell"]).decode(),"target":QUESTIONS[unit[0]],"outcome":label,
            "n":t["n"],"metric":"paired difference","direction":"higher","unit":units,
            "estimate":value,"interval":[lo,hi],"gain_sign":label,"report":"INDEX.md",
            "consumer":READS[unit[0]][to=="T"],"cost":{"charged":True,"includes_replay":True,
            "stage_cpu_seconds":cpu},"availability":"Registered generated panels only",
            "cutoff":"Excluded pilots before primary","horizon":"Whole panel",
            "rival":"Simpler competing arm in paired generator","limit":CAVEAT,
            "reason":"Paired 95 percent interval. Use both transfer columns for S.",
            "action":"Inspect calibration and gates before designing an independent check.",
            "aggregate":t,"result_sha256":item["result"]}


def inventory(folder,token,index,streams,units,created,closed=None):
    from runners.bind_v36 import validate_inventory
    inventory={}
    payload={"INDEX.md":((index.rstrip()+"\n").encode(),1)}
    require(index.splitlines()[0]==CAVEAT,"inventory caveat")
    for to in ("S","T"):
        lines=streams[to]
        require(len({line["id"] for line in lines})==len(lines),"duplicate NS1.2 id")
        payload["to-"+to+".jsonl"]=(b"".join(encode(x)+b"\n" for x in lines),len(lines))
    for name,(body,count) in payload.items():
        inventory[name]=dict(sha256=digest(body),bytes=len(body),count=count)
    manifest=dict(schema="NS1.2",sender="G",registration=token,packet=PACKET,
                  source="V38",split_version="40 excluded, separate primary and reserve",
                  seed="CRC32 layout roster",release_class="checked generated aggregates",
                  files=inventory,units=units,created_utc=created,closed=closed)
    target=folder/"manifest.json"
    if target.exists():
        old=read(target)
        require(old["registration"]==token,"foreign leaf")
        for k,v in old["units"].items():
            require(k in units and units[k]==v,"inventory regression")
    for name,(body,_) in payload.items():
        if not (folder/name).exists() or sha(folder/name)!=digest(body):
            rt.atomic(folder/name,body)
    rt.save(target,manifest)
    require(len(validate_inventory(folder))==sum(map(len,streams.values())),"leaf count")
    return sha(target)


def export(token,book,closed=None):
    streams={"S":[],"T":[]}
    index=[CAVEAT,"","# V38 generated calibrations","",
           "Exact checks are fixtures. All counts for scientific estimates exclude pilots.",
           "Each record carries a primary contrast and the complete cell aggregate.",
           "A failed instrument has no licensed advantage. A held unit has no observations.",
           "","| Unit | Disposition | Rows per reader | Digest |","|---|---|---:|---|"]
    units={}
    for unit,item in book.items():
        units[unit]=seal(item)
        count=0
        if item.get("executed") and unit!=SPECIAL:
            data=stage(item)
            count=len(data["cells"])
            for i,t in enumerate(data["cells"]):
                for to in streams:
                    streams[to].append(row(unit,to,item,i,t,data["cpu"]))
        disposition="exact fixture" if item.get("exact") else item["warrant"]
        index.append(f"| {unit} | {disposition} | {count} | {seal(item)} |")
    timing=read(OUT/"OPENING.json")
    index.extend(["","Informational single-panel projections including replay",""])
    for u,f in timing["forecasts"].items():
        index.append(f"- {u} took {f['first']['elapsed']:.3f} seconds. Projected primary worker seconds {f['seconds_with_replay']['primary']:.1f}.")
    if closed:
        index.extend(["",f"The V38 queue is empty at {closed['utc']} UTC and {closed['pacific']} Pacific."])
    return inventory(LEAF/("02-close" if closed else "01-bind"),token,"\n".join(index),
                     streams,units,read(OUT/"T0.json")["utc"],closed)


def open_leaf(token,book,forecasts):
    once(OUT/"OPENING.json",dict(plan=token,forecasts=forecasts,exact=book))
    path=LEAF/"01-bind"/"manifest.json"
    if not path.is_file() or len(read(path)["units"])<=len(book):
        export(token,book)

def crossover_figure(curve):
    """Paired changes from neutral. Use a common vertical scale within each panel."""
    layers=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 438">',
            '<title>Generated differences from neutral by prior culpability</title>',
            '<rect width="760" height="438" fill="#fff"/>',
            '<g font-family="sans-serif" font-size="14" fill="#243449">',
            '<text x="70" y="26" fill="#ac4018">Hollow apology</text>',
            '<text x="245" y="26" fill="#12676d">Structural change</text>']
    for index,metric in enumerate(("rage","exit")):
        yc=132+index*184
        names=[metric,"structural_"+metric]
        lim=max(.01,max(abs(rec[k]) for rec in curve for k in names))
        layers.append(f'<text x="70" y="{yc-80}">{metric.capitalize()} difference</text>')
        for direction in (-1,0,1):
            y=yc-direction*68
            layers.extend([f'<text x="64" y="{y+4}" text-anchor="end">{lim*direction:.3f}</text>',
                           f'<path d="M70 {y} H730" stroke="#b7c7cd"/>'])
        for k,color in zip(names,("#ac4018","#12676d")):
            points=" ".join(f'{70+660*t["q"]:.1f},{yc-68*t[k]/lim:.2f}' for t in curve)
            layers.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.3" points="{points}"/>')
    layers.extend(f'<text x="{70+165*i}" y="405" text-anchor="middle">{i/4:.2f}</text>' for i in range(5))
    layers.append('<text x="400" y="429" text-anchor="middle">Prior culpability</text></g></svg>')
    return "\n".join(layers).encode()


def format_num(v):
    return "unavailable" if v is None else f"{v:.5g}"


def file_family(token,book,current):
    if current==SPECIAL:
        for f in ("P","M"):
            family_page(token,book,f)
    else:
        family_page(token,book,current[0])
    path=LEAF/"01-bind"/"manifest.json"
    if not path.exists() or len(read(path)["units"])<=len(book):
        export(token,book)


def family_page(token,book,f):
    report=[CAVEAT,"",f"# {f} · Generated calibration","",QUESTIONS[f],"",CONSTANTS[f],
            "The frozen [design](DESIGN_CHECK.md) gives the equations, costs and grids.","",
            "## Follows from the build vs. learned from simulation","",BUILT[f],
            "The tables measure the frequency, sign and size of the resulting differences across independent panels.",
            "A null gate is a calibration check. An expected lead can miss even when that gate passes.",""]
    for unit,item in book.items():
        if unit[0]!=f or unit[-1]=="0" and unit in EXACT or unit==SPECIAL:
            continue
        report.extend([f"## {unit} · {item['warrant']}",""])
        if not item.get("executed"):
            report.extend([f"Held by {item['held_by']}. No primary panel was counted.",""])
            continue
        data=stage(item)
        gate=data["gate"]
        cells=data["cells"]
        boundary=boundaries(unit,cells)
        once(OUT/unit/"BOUNDARIES.json",dict(result=item["result"],boundary=boundary))
        link=f"../../../results/v38/{unit}"
        report.extend([f"The independent audit covered {len(cells)} cells with {cells[0]['n']} panels each. "
                       f"Attempt {item['attempt']} had {len(gate['failures'])} failed checks. "
                       f"See [all contrasts and gates]({link}/{item['attempt']}/primary.json) and "
                       f"[boundaries]({link}/BOUNDARIES.json).",""])
        if unit in ("P2",RESERVE[0]):
            report.extend(["First tested schedule reaching .80 power by trait index 0 through 4. "
                           "A dash means no tested schedule reached the target.","",
                           "| Reliability | Logged | Dose | Trait | Per person | Per decision |","|---:|---|---:|---:|---:|---:|"])
            report.extend(f"| {x['reliability']} | {x['logged']} | {x['dose']} | {x['trait']} | {x['first_80'] or '–'} | {x['first_ki'] or '–'} |" for x in boundary)
            report.append("")
        if unit=="R2":
            rt.atomic(DOC/"R2.svg",crossover_figure(boundary["curve"]))
            report.extend(["![Change from neutral across the prior grid](R2.svg)",""])
            report.extend([f"First grid point with higher rage and exit together is {format_num(boundary['first_both'])}.",
                           "","| Prior | Rage gap | Exit gap | Rule change rage gap | Rule change exit gap |",
                           "|---:|---:|---:|---:|---:|"])
            for x in boundary["curve"]:
                report.append("| "+" | ".join(format_num(v) for v in x.values())+" |")
            report.append("")
        if gate["checks"]:
            report.extend(["Null, rival and ordering checks are recorded below.","","```json",
                           json.dumps(gate,ensure_ascii=False,indent=1),"```",""])
        report.extend(["| Cell | Primary difference | Mean | 95% interval | Counts or diagnostics |",
                       "|---|---|---:|---|---|"])
        for t in cells:
            label,_,(v,lo,hi)=choose(unit,t)
            n=t["n"]
            if f=="P":
                notes=f"B {t['b']}/{n}, A {t['a']}/{n}, ties {t['ties']}, individual {t['arrows']}"
            elif f=="M":
                notes=f"calls {t['calls']}/{n}, untied {t['untied']}, detection {format_num(t['correct'])}, false {format_num(t['false'])}"
                if unit=="M3":
                    notes+=f", projection detection {format_num(t['projection_sensitivity'])}, false {format_num(t['projection_false'])}, MAE {format_num(t['projection_mae'])}"
            elif f=="R":
                notes="exact winners "+", ".join(t["arms"][j] for j in t["winner"])
                if "false" in t:
                    notes+=f", false {t['false']}/{n}"
            else:
                notes="both transfers "+encode(t["paired"]).decode()
            report.append(f"| `{encode(t['cell']).decode()}` | {label} | {v:.6g} | [{lo:.6g}, {hi:.6g}] | {notes} |")
        report.append("")
    if f=="S" and "S2" in book and all(book[u].get("executed") for u in ("S1","S2")):
        from .scoring import holm
        step=holm(stage(book["S1"])["cells"],stage(book["S2"])["cells"])
        qualified=all(book[u]["warrant"]=="DESCRIPTIVE ONLY" for u in ("S1","S2"))
        once(OUT/"HOLM.json",dict(plan=token,eligible=qualified,tests=step))
        report.extend(["## Holm across both leads","",f"Eligible after instrument controls {qualified}.",
                       "","```json",encode(step).decode(),"```",""])
    report.extend(["## Replay and solver checks","",
                   "Both archived passes match by digest. A separate pass recomputed the paired intervals, calls and cell means."])
    if f in "PM":
        report.append("Independent matrix comparison pending." if SPECIAL not in book else
                      "Independent matrix comparison "+encode(book[SPECIAL]["parity"][f+"1"]).decode()+".")
    if f=="R":
        report.append("The R1 control table gives the 32 corner comparisons and the earlier recursion count.")
        report.append("Two complete plans exhaust the two possible floors. Extra menu items incur comparison cost without expanding coverage.")
    report.extend(["","## Reads to S and Reads to T","",
                   f"Reads to S inform {READS[f][0]}. Reads to T inform {READS[f][1]}. "
                   "Only generated aggregates enter [the exchange](../../exchange/NS1/G/dec22a/01-bind/INDEX.md)."])
    page(DOC/(f+".md"),"\n".join(report))


def close(token,book):
    from runners.bind_v36 import validate_inventory
    require(tuple(book)==EXACT+ORDER,"unfinished roster")
    name=OUT/"CLOSE.json"
    if not name.exists():
        now=datetime.fromisoformat(rt.utc())
        once(name,dict(plan=token,utc=now.isoformat(),
                       pacific=now.astimezone(ZoneInfo("America/Los_Angeles")).isoformat(),book=seal(book)))
    closed=read(name)
    require(closed["book"]==seal(book) and closed["plan"]==token,"closure")
    validate_inventory(LEAF/"01-bind")
    for unit,item in book.items():
        if unit in EXACT:
            require(sha(OUT/(unit+".json"))==item["result"],"exact receipt")
        elif item.get("executed") and unit!=SPECIAL:
            final=stage(item)
            pilot=stage(item,"pilot")
            require(final["prior"]==sha(OUT/unit/str(item["attempt"])/"pilot.json") and
                    len(pilot["cells"])==len(final["cells"]),"pilot and primary link")
        elif unit==SPECIAL:
            for k,v in item["parity"].items():
                require(sha(OUT/SPECIAL/(k+".json"))==v["result"],"matrix result")
    leaf=export(token,book,closed)
    report=[CAVEAT,"","# V38 theory return","",
            f"The V38 queue is empty at {closed['utc']} UTC and {closed['pacific']} Pacific.","",
            "| Unit | Warrant | Failed checks on final attempt |","|---|---|---:|"]
    for u,b in book.items():
        label=b["warrant"]
        if b.get("exact"):
            label+=" · fixture only"
        if b.get("held_by"):
            label+=" · held by "+b["held_by"]
        report.append(f"| {u} | {label} | {b.get('failures','–')} |")
    jobs=[read(p) for p in (rt.HOME/"runs").glob("*/*.json")]
    active=sum(v["seconds"] for v in jobs if v["plan"]==token)
    cpu=sum(v["cpu"] for v in jobs if v["plan"]==token)
    faults=[read(p) for p in (rt.HOME/"faults").glob("*.json")]
    idle=sum(v["seconds"] for v in faults)
    report.extend(["",f"Completed shard work took {active:.1f} worker seconds and {cpu:.1f} CPU seconds including independent audits. "
                   f"Recorded ready-idle faults took {idle:.1f} seconds. Target zero. "
                   "The count excludes predecessor occupancy, setup and any unobserved outage gap.",
                   "",f"The 02-close manifest SHA-256 is `{leaf}`.","",
                   "Consult [P](P.md), [M](M.md), [R](R.md) and [S](S.md) for counts, intervals, "
                   "any failed gates and the assumptions limiting interpretation. External anchors remain conditional."])
    page(DOC/"THEORY_RETURN.md","\n".join(report))
    once(OUT/"VERIFY.json",dict(plan=token,book=seal(book),leaf=leaf,
                               theory=sha(DOC/"THEORY_RETURN.md")))
