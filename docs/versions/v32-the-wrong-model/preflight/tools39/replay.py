"""replay.py: run one made world on this machine and compare its table with the bundle's.

  python replay.py <name> [--bundle <folder>] [--keep <file>] [--ok <file>]
      <name> is the made world's name without "pf_" and ".py" (for example: own_cross).
      --keep saves the fresh table. --ok writes a one-line result file only when the replay
      passes (exit 0), so a queue can name it in needs_files.

It copies the bundle's scripts into a scratch folder, runs pf_<name>.py there (the bundle's own
files are not touched), and compares the fresh table with the bundle's pf_<name>.txt.

It prints one line and exits:
  0  "identical"                      every byte the same
  0  "within one run: ..."            same rows and columns; no share differs by more than one run of
                                      that row's N_REP, and no other figure by more than 0.01
  1  "differs: ..."                   anything else (the count of cells out of tolerance, the largest)
  2  "failed: ..."                    the script did not finish or wrote no table

A cell counts as a share when, in both tables, its value times the row's N_REP is a whole number
between 0 and N_REP. Library versions are printed on every run, since a different numpy can draw
different random numbers and that, not a fault, is the usual reason for a difference.
Standard library only (the made world itself needs numpy and scipy).
"""
import os
import shutil
import subprocess
import sys
import tempfile


def read(path):
    lines = [ln for ln in open(path, encoding="utf-8").read().split("\n") if ln.strip()]
    return [ln.split("\t") for ln in lines]


def is_num(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def compare(old, new):
    """Return (state, text). old and new are lists of rows (lists of cells); row 0 is the header."""
    if old == new:
        return 0, "identical"
    if len(old) != len(new) or any(len(a) != len(b) for a, b in zip(old, new)) or old[0] != new[0]:
        return 1, "differs: the tables have different rows or columns"
    hdr = old[0]
    n_col = hdr.index("N_REP") if "N_REP" in hdr else None
    out, worst, worst_at, text_diff = 0, 0.0, "", 0
    for i in range(1, len(old)):
        n = None
        if n_col is not None and is_num(old[i][n_col]):
            n = float(old[i][n_col])
        for j, (a, b) in enumerate(zip(old[i], new[i])):
            if a == b:
                continue
            if not (is_num(a) and is_num(b)):
                text_diff += 1
                continue
            x, y = float(a), float(b)
            share = (n is not None and n > 0 and 0 <= x <= 1 and 0 <= y <= 1
                     and abs(x * n - round(x * n)) < 1e-6 * n + 1e-3 and abs(y * n - round(y * n)) < 1e-6 * n + 1e-3)
            tol = (1.0 / n + 1e-9) if share else 0.01 + 1e-9
            d = abs(x - y)
            if d > worst:
                worst, worst_at = d, "row %d, %s" % (i, hdr[j])
            if d > tol:
                out += 1
    if text_diff:
        return 1, "differs: %d cells that are not numbers changed" % text_diff
    if out:
        return 1, "differs: %d cells out of tolerance; the largest difference is %.4f (%s)" % (out, worst, worst_at)
    return 0, "within one run: the largest difference is %.4f (%s)" % (worst, worst_at)


def versions():
    v = ["python " + sys.version.split()[0]]
    for mod in ("numpy", "scipy"):
        try:
            m = __import__(mod)
            v.append("%s %s" % (mod, m.__version__))
        except Exception:
            v.append("%s missing" % mod)
    return ", ".join(v)


def main(argv):
    if len(argv) < 2 or argv[1].startswith("-"):
        print(__doc__)
        return 2
    name = argv[1]
    here = os.path.dirname(os.path.abspath(__file__))
    bundle = os.path.dirname(here)
    keep = ok = None
    if "--ok" in argv:
        ok = os.path.abspath(argv[argv.index("--ok") + 1])
    if "--bundle" in argv:
        bundle = os.path.abspath(argv[argv.index("--bundle") + 1])
    if "--keep" in argv:
        keep = os.path.abspath(argv[argv.index("--keep") + 1])
    script = os.path.join(bundle, "pf_%s.py" % name)
    table = os.path.join(bundle, "pf_%s.txt" % name)
    print("replay %s on %s" % (name, versions()))
    if not (os.path.exists(script) and os.path.exists(table)):
        print("failed: pf_%s.py or its table is not in %s" % (name, bundle))
        return 2
    work = tempfile.mkdtemp(prefix="replay_")
    try:
        for f in os.listdir(bundle):
            if f.endswith(".py"):
                shutil.copy(os.path.join(bundle, f), os.path.join(work, f))
        if os.path.isdir(os.path.join(bundle, "ops")):
            shutil.copytree(os.path.join(bundle, "ops"), os.path.join(work, "ops"),
                            ignore=shutil.ignore_patterns("__pycache__"))
        r = subprocess.run([sys.executable, "-B", "pf_%s.py" % name], cwd=work,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        fresh = os.path.join(work, "pf_%s.txt" % name)
        if r.returncode != 0 or not os.path.exists(fresh):
            tail = r.stderr.decode("utf-8", "replace").strip().split("\n")[-3:]
            print("failed: exit %d; %s" % (r.returncode, " | ".join(tail)))
            return 2
        if keep:
            shutil.copy(fresh, keep)
        state, text = compare(read(table), read(fresh))
        print(text)
        if ok and state == 0:
            os.makedirs(os.path.dirname(ok), exist_ok=True)
            with open(ok, "w", encoding="utf-8") as f:
                f.write("%s: %s; %s\n" % (name, text, versions()))
        return state
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
