"""This is a demonstration in a made world, not evidence about people."""
import argparse
import shutil
import time

from runners import run_v37 as q, audit_v37 as audit
from runners.register_v37_c2 import checked_seeds
import numpy as np
import psutil
from ghostscale.validation.soundingline.v37 import calibrate as cal, g, g_repair
from ghostscale.validation.soundingline.v37.base import (
    CAVEAT, DOC, FLOOR, HOME, OUT, PACKET, ROOT, archive, authorize, digest,
    read, require, save, sha, utc)

LOCAL = HOME / "G-repair"
PLAN = OUT / "plans/G_REPAIR.json"
STAGES = ("Gpilot", "G1", "G2")
CONTROL = "fd161bae03329561b11e950798706ff33341ebe4325ebd4ffb79d77b61043859"


def previous_keys():
    keys = set(checked_seeds())
    for path in [HOME/"waves/C2", HOME/"A1", HOME/"A1-r1"]:
        earlier = read(path/"keys.json")
        spec = read(path/"spec.json")
        require(q.seal(spec) == read(path/"seal.json")["id"] and
                q.seal(earlier) == spec["keys"], "earlier registration")
        extra = set(map(int, earlier))
        require(not keys.intersection(extra), "prior overlap")
        keys.update(extra)
    return keys


def layouts(namespace):
    rosters = {"Gpilot": [(c, 40) for c in g.pilots()]}
    for w in STAGES[1:]:
        rosters[w] = cal.roster(w, {}, {})
    return {w: [[dict(c, repair=1, namespace=namespace), n] for c, n in cells]
            for w, cells in rosters.items()}


def addresses(rosters):
    seen = {}
    for w, cells in rosters.items():
        for c, n in cells:
            for rep in range(n):
                streams = q.streams(w, cal.configuration(w, c, rep), rep)
                if len(streams) != 2 or seen.keys() & streams.keys():
                    return None
                seen.update({k: digest(v) for k, v in streams.items()})
    return {str(k): v for k, v in seen.items()}


def register():
    require(not (LOCAL/"seal.json").exists() and not PLAN.exists(), "single repair")
    prior = OUT/"G1_AUDIT.json"
    require(sha(prior) == CONTROL and not read(prior)["gates"]["passed"] and
            q.status(HOME/"waves/G1")["state"] == "diagnose", "expected original miss")
    seen = previous_keys()
    namespace = 0
    while True:
        rosters = layouts(namespace)
        keys = addresses(rosters)
        if keys and seen.isdisjoint(map(int, keys)):
            break
        namespace += 1
    require(len(keys) == 2*(80+3200+5760), "coverage")
    pins = q.pins("G")
    for name in [prior, DOC/"G1_DIAGNOSIS.md", OUT/"EXACT.json", ROOT/"runners/audit_v37.py",
                 ROOT/"runners/register_v37_c2.py", ROOT/"runners/repair_v37_g.py",
                 ROOT/q.SCI/"g_repair.py", ROOT/"tests/test_v37_recovery.py"]:
        pins[name.relative_to(ROOT).as_posix()] = sha(name)
    spec = dict(caveat=CAVEAT, packet=PACKET, pins=pins, registered=utc(), prior=len(seen),
                stages=rosters, namespace=namespace, key_count=len(keys), keys=q.seal(keys))
    token = q.seal(spec)
    cap = HOME/"capsules"/token
    for key, value in pins.items():
        target = cap/key
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT/key, target)
        require(sha(target)==value, "source copy")
    save(LOCAL/"keys.json", keys)
    save(LOCAL/"spec.json", spec)
    save(PLAN, dict(spec, identity=token))
    save(LOCAL/"seal.json", dict(id=token))
    print(token, namespace, len(seen), len(keys), flush=True)


def binding():
    spec = read(LOCAL/"spec.json")
    token = read(LOCAL/"seal.json")["id"]
    q.check(spec, token, ROOT)
    q.check(spec, token, HOME/"capsules"/token)
    require(read(PLAN)==dict(spec, identity=token), "public plan")
    keys = read(LOCAL/"keys.json")
    require(q.seal(keys)==spec["keys"] and keys==addresses(spec["stages"]), "address mismatch")
    return spec, token


def qualification(obs):
    stats = {}
    for j, world in enumerate(("arrow", "lagged")):
        require(len(obs[world])==40, "pilot denominator")
        estimates = np.array([r["ceiling"]["estimate"][j] for r in obs[world]])
        se = np.array([r["ceiling"]["se"][j] for r in obs[world]])
        mean, sem = estimates.mean(), estimates.std(ddof=1)/np.sqrt(40)
        covered = int((abs(estimates-.25)<=1.96*se).sum())
        stats[world] = dict(mean=mean, sem=sem, covered=covered,
                            passed=bool(abs(mean-.25)<=2*sem and covered>=34))
    return dict(passed=all(t["passed"] for t in stats.values()), terms=stats)


def counts(wave, calls):
    # A missing ceiling fit is never a negative call.
    if wave != "G2":
        return cal.tally(calls)
    require(len(calls)==40 and all(("ceiling_current" in row)==(i<20)
                                   for i, row in enumerate(calls)), "map pairing")
    return cal.tally([{key: row.get(key) for key in calls[0]} for row in calls])


def batches(wave, index, n):
    start = 0
    while start < n:
        stop = 1 if (wave, index, start)==("Gpilot", 0, 0) else min(n, start+5)
        yield start, stop
        start = stop


def stage(spec, token, wave, prior):
    proc = psutil.Process()
    cells = spec["stages"][wave]
    contract = dict(wave=wave, qualification={})
    bulk = archive()/"G-repair"/token/wave
    path = OUT/(wave+"_REPAIR.json")
    state = dict(wave=wave, id=token, started=utc(), pid=proc.pid, created=proc.create_time(),
                 complete=0, total=sum(n for _, n in cells), cpu=0., elapsed=0.,
                 heartbeat=utc(), state="running")
    save(LOCAL/"STATUS.json", state)
    tables, receipts, pilots = [], [], {}
    for i, (cell, n) in enumerate(cells):
        observations, calls = [], []
        for start, stop in batches(wave, i, n):
            require(not (HOME/"STOP").exists() and not (LOCAL/"STOP").exists(), "operator stop")
            require(min(shutil.disk_usage(archive()).free, shutil.disk_usage(LOCAL).free)
                    > FLOOR+2**30, "storage")
            folder = bulk/f"{i:04d}-{start:03d}"
            done = list(folder.glob("*/complete.json"))
            require(len(done)<=1 and not list(folder.glob("*/failed.json")), "attempt history")
            if done:
                dest = done[0].parent
            else:
                require(not path.exists(), "missing archived batch")
                dest = folder/f"try-{len(list(folder.glob('try-*'))):03d}"
                dest.mkdir(parents=True)
                save(dest/"identity.json", dict(pid=proc.pid, created=proc.create_time(), id=token,
                     wave=wave, cell=i, start=start, stop=stop, started=utc(), prior=prior))
                cpu = time.process_time()
                try:
                    q.execute(dest, contract, token, i, cell, start, stop, g_repair.panel, HOME)
                except BaseException as exc:
                    save(dest/"failed.json", dict(error=str(exc), cpu=time.process_time()-cpu, ended=utc()))
                    raise
            proof, rows = q.resolve(dest, token, i, start, stop)
            lease = read(dest/"identity.json")
            require(all(lease[k]==proof[k] for k in ("id","cell","start","stop")) and
                    lease["wave"]==wave and lease["prior"]==prior, "attempt binding")
            decisions = []
            for row in rows:
                cfg = cal.configuration(wave, cell, row["rep"])
                result = row["result"]
                decision = audit.independent(wave, row, cfg, {})
                require(decision==cal.summarize(wave, cfg, result, {}, row["rep"]), "independent call")
                decisions.append(decision)
                observations.append(result)
            require(q.seal(decisions)==proof["decisions"], "decisions")
            if wave=="Gpilot" and i==0 and start==0:
                timing = dict(elapsed=proof["elapsed"], cpu=proof["cpu"],
                              reports=rows[0]["result"]["reports"],
                              pilot_seconds=80*proof["elapsed"], G1_seconds=3200*proof["elapsed"],
                              G2_seconds=sum(c["days"]*n for c,n in spec["stages"]["G2"])*proof["elapsed"],
                              basis="First excluded pair, including compilation. Full fit time at both map halves.")
                state["first"] = timing
                print("First pair checked", timing, flush=True)
            calls.extend(decisions)
            receipts.append(dict(key=dest.relative_to(bulk).as_posix(), sha=sha(dest/"complete.json")))
            state.update(complete=state["complete"]+len(rows), heartbeat=utc(), cpu=state["cpu"]+proof["cpu"],
                         elapsed=state["elapsed"]+proof["elapsed"], last=receipts[-1])
            save(LOCAL/"STATUS.json", state)
        require(len(calls)==n, "denominator")
        if wave=="Gpilot":
            pilots[cell["world"]] = observations
        table = dict(cell=cell, n=n, counts=counts(wave, calls), detail=audit.summarize(wave, observations))
        tables.append(table)
        loc = LOCAL/wave/f"{i:04d}.json"
        if loc.exists():
            require(q.seal(table)==q.seal(read(loc)), "cell drift")
        else:
            save(loc, table)
    gates = qualification(pilots) if wave=="Gpilot" else cal.gates(wave, tables)
    q.check(spec, token, ROOT)
    summary = dict(caveat=CAVEAT, packet=PACKET, registration=token, prior=prior, wave=wave,
                   panels=state["complete"], worker_cpu=state["cpu"], elapsed=state["elapsed"],
                   tables=tables, receipts=receipts, gates=gates, first=state.get("first"),
                   state="verified" if gates["passed"] else "INSTRUMENT FAILED")
    if path.exists():
        require(q.seal(read(path))==q.seal(summary), "settled result changed")
    else:
        save(path, summary)
    state.update(heartbeat=utc(), state=summary["state"], audit=sha(path))
    save(LOCAL/"STATUS.json", state)
    print(wave, gates, flush=True)
    return gates["passed"], sha(path)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--register", action="store_true")
    mode.add_argument("--work", action="store_true")
    args = parser.parse_args()
    authorize()
    if args.register:
        with q.exclusive(HOME/"registration.lock"):
            register()
        return
    with q.exclusive(HOME/"build.lock"):
        spec, token = binding()
        prior = CONTROL
        try:
            for wave in STAGES:
                passed, prior = stage(spec, token, wave, prior)
                if not passed:
                    break
        except BaseException as exc:
            save(LOCAL/"STATUS.json", dict(q.status(LOCAL), state="fault", error=str(exc), heartbeat=utc()))
            raise


if __name__=="__main__":
    main()
