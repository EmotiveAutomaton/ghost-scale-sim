"""This is a demonstration in a made world, not evidence about people."""
import zlib
from runners import run_v37 as q
from ghostscale.validation.soundingline.v37 import c, calibrate as cal
from ghostscale.validation.soundingline.v37.base import (
    CAVEAT, HOME, OUT, PACKET, authorize, encode, read, require, save, sha, utc)


def checked_seeds():
    seen = {}
    for wave in ("C1", "E", "G1", "G2"):
        folder = HOME / "waves" / wave
        keys = read(folder / "keys.json")
        spec = read(folder / "spec.json")
        require(q.seal(keys) == spec["keys"] and
                q.seal(spec) == read(folder / "seal.json")["id"], "prior binding")
        require(not seen.keys() & set(map(int, keys)), "prior streams overlap")
        seen.update({int(k): wave for k in keys})

    def add(row):
        k = zlib.crc32(encode(["V37", *row]))
        require(k not in seen, "excluded stream overlaps")
        seen[k] = "excluded"

    for family in ("C", "E", "G"):
        plan = read(HOME / ("pilot-" + family) / "plan.json")
        qual = read(OUT / (family + "_PILOTS.json"))
        require(q.seal(plan) == qual["token"] and qual["passed"], "pilot binding")
        for cell in plan["cells"]:
            for rep in range(40):
                for row in cal.addresses(family, cell, rep):
                    if family == "C" and row[3] != "observations":
                        continue
                    row[1] = "pilot"
                    add(row)
    for i in range(40):
        add(["C", "moment", dict(c.REF, noise=0., world="own"), "own", i])
    return seen


def allocate(cells, seen):
    """Retain the original cell unless an address is occupied. No outcome input."""
    revised, changes = [], []
    for i, (cell, n) in enumerate(cells):
        nonce = 0
        while True:
            layout = dict(cell, seed_namespace=nonce) if nonce else cell
            keys = [k for j in range(n) for k in q.streams("C2", layout, j)]
            require(len(keys) == len(set(keys)) == 2 * n, "internal collision")
            overlap = {str(k): seen[k] for k in keys if k in seen}
            if not overlap:
                break
            changes.append(dict(cell=i, previous=nonce, overlaps=overlap))
            nonce += 1
        revised.append((layout, n))
        seen.update(dict.fromkeys(keys, "C2"))
    return revised, changes


def main():
    authorize()
    with q.exclusive(HOME / "registration.lock"):
        seen = checked_seeds()
        qualification = read(OUT / "C_PILOTS.json")
        pilot = read(HOME / "pilot-C" / "plan.json")
        default = cal.roster
        cells, changes = allocate(default("C2", qualification, pilot), seen)
        require(len(cells) == 144 and sum(n for _, n in cells) == 2880, "roster")
        record = OUT / "C2_STREAMS.json"
        plan = dict(caveat=CAVEAT, packet=PACKET, handler=sha(__file__),
                    changes=changes, checked=len(seen), roster=q.seal(cells))
        if record.exists():
            require(dict(read(record), registered=None) == dict(plan, registered=None), "correction drift")
        else:
            save(record, dict(plan, registered=utc()))
        # Supply the collision-checked layout only to this registration process.
        # The unmodified capsule reads it from the sealed specification.
        def prepared(wave, qual, prior):
            require(wave == "C2" and qual == qualification and prior == pilot, "wrong registration")
            return cells
        try:
            cal.roster = prepared
            q.register(["C2"])
        finally:
            cal.roster = default
        require(q.seal(read(OUT / "plans/C2.json")["cells"]) == plan["roster"], "sealed cells")
        print("Streams checked", len(seen), changes)


if __name__ == "__main__":
    main()
