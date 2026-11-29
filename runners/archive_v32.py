"""Attach the verified V32 world traces to the existing Ghost raw archive."""
import argparse
import json
from pathlib import Path

from ghostscale.validation.soundingline.v23.common import digest, read
from runners.annex_storage import register_many


def retain(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Previously sealed evidence changed at {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as sink:
        sink.write(data)


def archive(state, repo):
    public = repo/"results/v32"
    validity = read(public/"FINAL_VALIDITY.json")
    if not validity["passed"] or validity["result_files"]["TRACE_HASHES.json"] != digest(public/"TRACE_HASHES.json"):
        raise ValueError("Complete evidence audit required")
    a = read(state/"ACCEPTANCE.json")
    external = Path(a["external"])
    policy = read(state.parent/"STORAGE_POLICY.json")
    destination = Path(policy["evidence_root"])
    if external.resolve() != (destination/"v32-the-wrong-model").resolve():
        raise ValueError("V32 output differs from configured archive")
    receipts = []
    for key, r in read(public/"TRACE_HASHES.json").items():
        job = state/"jobs"/key
        folder = external/key
        terminal = read(job/"COMPLETE.json")
        if terminal["state"] != "VERIFIED" or terminal["result_sha256"] != r["result_sha256"] or digest(job/"RESULT.json") != r["result_sha256"]:
            raise ValueError("Source result changed")
        for name in ("RESULT.json","COMPLETE.json"):
            retain(folder/"receipts"/name, (job/name).read_bytes())
        files = {}
        for name, sha in r["points"].items():
            path = folder/name
            before = path.stat()
            if digest(path) != sha or before.st_mtime_ns != path.stat().st_mtime_ns:
                raise ValueError("Sealing detected a changed V32 point file")
            files[name] = dict(sha256=sha, size=before.st_size, mtime_ns=before.st_mtime_ns)
        receipt = dict(kind="v32-external-job", stage="EXTERNAL_COMPLETE_HASHED", relative=f".local/v32/jobs/{key}/output",
                       target=str(folder), terminal_sha256=digest(job/"COMPLETE.json"), files=files)
        output = state/"archive"/(key+".json")
        retain(output, (json.dumps(receipt,sort_keys=True)+"\n").encode())
        receipts.append(output)
    return register_many(repo,destination,state/"archive",receipts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state",type=Path)
    args = parser.parse_args()
    print("Registered V32 bundles:",len(archive(args.state.resolve(),Path(__file__).resolve().parents[1])))
