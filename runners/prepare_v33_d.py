"""Freeze Family D after successful excluded calibration and time diary zero."""
import shutil
import subprocess
import sys

from runners.fit_v33_d import ROOT, m, pins, save, scientific_files
from runners.run_v33_d import read


def prepare():
    controls = read(ROOT / "controls.json")
    if not all(c["passed"] for c in controls["null"].values()):
        raise ValueError("Zero-weight checks failed")
    if len({m.seed(k, i) for k in m.CELLS for i in range(20)}) != 280:
        raise ValueError("Overlapping seed streams")
    if shutil.disk_usage(ROOT).free < 5 * 2**30 + 64 * 2**20:
        raise RuntimeError("Insufficient space for small receipts")
    snap = ROOT / "source"
    snap.mkdir()
    for path in scientific_files():
        shutil.copyfile(path, snap / path.name)
    save(ROOT / "pins.json", pins())
    subprocess.run([sys.executable, "-B", "-m", "runners.fit_v33_d", "0", "1000"], check=True)


if __name__ == "__main__":
    prepare()
