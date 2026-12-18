"""Extract the reviewed public AQ2 functions and aggregates. No private data."""
import ast
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

SOURCE = Path("../.local/v33/D/inputs")
DEST = Path("ghostscale/validation/soundingline/v33/diaries")
REF = "ad42ea2fbf05be3b1909fad853aa72dcbeb629fa"
OP = "dc7750ce313349b89eddaf29e0a1d989efc4a3e7ec8cd885a5c5ddfe22e5d79c"
NAMES = ("int_angry", "int_excluded")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def extract():
    if (SOURCE / "ref.txt").read_text().strip() != REF:
        raise ValueError("Wrong public revision")
    files = {}
    copied = {}

    def read(name):
        data = (SOURCE / name).read_bytes()
        files[name] = digest(data)
        return data

    def take(name, *names):
        data = read(name + ".py")
        lines = data.splitlines(keepends=True)
        found = {}
        for node in ast.parse(data).body:
            if isinstance(node, ast.FunctionDef):
                key = node.name
            elif isinstance(node, ast.Assign):
                key = ast.unparse(node.targets[0])
            else:
                continue
            if key in names:
                found[key] = b"".join(lines[node.lineno - 1:node.end_lineno])
        copied[name + ".py"] = {k: digest(found[k]) for k in names}
        return b"\n".join(found[k] for k in names)

    with ZipFile(SOURCE / "PREFLIGHT_2026-12-15_SL.zip") as z:
        op = z.read("PREFLIGHT_2026-12-15_SL/ops/op_pairs.py")
    files["PREFLIGHT_2026-12-15_SL.zip"] = digest((SOURCE / "PREFLIGHT_2026-12-15_SL.zip").read_bytes())
    if digest(op) != OP:
        raise ValueError("Operator mismatch")
    outputs = {"op_pairs.py": op}
    outputs["diary.py"] = take("week11_topup_diary", "FEATURES", "FEELINGS", "PARTNERS")
    outputs["clock.py"] = b"from . import diary\n\n\n" + take("week11_r44_clock", "pairs")
    outputs["bind.py"] = (b"import pandas as pd\nfrom . import clock\n"
                          b"from .diary import FEATURES, FEELINGS, PARTNERS\n\n"
                          + take("week11_r44_aq2_bind", "BAD", "FULL", "adjacent", "clean", "other"))
    outputs["row.py"] = (b"from collections import Counter\nimport numpy as np\nimport pandas as pd\n"
                         b"from . import bind\n\n"
                         + take("week11_r44_common", "interval") + b"\n"
                         + take("week11_r44_aq2", "F", "SHORT", "LEGS", "(PRIMARY, ALT)", "split",
                                "matrices", "draw", "linear_only", "fit", "compare", "reading", "invented"))
    raw = {k: json.loads(read(f"AQ2-{k}.json"))["aggregate"]["cells"] for k in ("all", "clean", "bind")}
    levels = raw["bind"]["levels"]
    report = read("W11-AQ2-bind.md").decode()
    published = {r["quantity"]: float(r["estimate"]) for r in
                 csv.DictReader(read("W11-AQ2-bind.csv").decode().splitlines())}
    assert "20,905" in report and published["Pairs with all twelve answers"] == raw["bind"]["complete"]["pairs"]
    for key, z in levels.items():
        name = key.removeprefix("status_").removeprefix("int_")
        assert z["floor"] == published[name + " / floor"] == 1
        for i, count in enumerate(z["counts"], 1):
            assert count == published[f"{name} / level {i} count"]
            assert count / z["answers"] == z["shares"][i - 1]
    real = {}
    for cut in ("all", "clean"):
        real[cut] = {}
        for name in NAMES:
            z = raw[cut][name]
            real[cut][name] = {side: {key: item["est"] for key, item in z[side]["coef"].items()}
                               for side in ("forward", "mirror")}
            real[cut][name]["people"] = z["forward"]["counts"]["clusters_in_pairs"]
            real[cut][name]["ordered"] = z["contrasts"]["criticised_less_ignored"]["ordered"]
    data = dict(revision=REF, sha256=files, copied=copied, modules={k: digest(v) for k, v in outputs.items()},
                levels=levels, real=real, complete=raw["bind"]["complete"])
    outputs["binding.json"] = (json.dumps(data, indent=2) + "\n").encode()
    for name, data in outputs.items():
        path = DEST / name
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError(f"Different copy of {name}")
        else:
            path.write_bytes(data)
    print("Verified source files, operator, six-level counts and copies", len(files), len(outputs))


if __name__ == "__main__":
    extract()
