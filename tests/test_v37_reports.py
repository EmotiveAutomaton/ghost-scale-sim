"""This is a demonstration in a made world, not evidence about people."""
from ghostscale.validation.soundingline.v37.base import DOC, OUT, ROOT, read, sha


def test_v37_a1_report():
    plan = read(OUT/"plans/A1_r1.json")["stages"]
    archive = read(OUT/"CHECKED_ARCHIVES.json")["A1"]
    lines = (DOC/"A1.md").read_text(encoding="utf-8").splitlines()
    for stage in ("pilot", "screen", "primary"):
        size = len(plan[stage]["cases"]) * plan[stage]["schedule"][0]
        assert archive[stage]["pairs"] == size
        assert archive[stage]["sha"] == sha(OUT/f"A1_{stage.upper()}.json")
    pilot, screen, full = [plan[k]["schedule"][0] for k in ("pilot", "screen", "primary")]
    assert (pilot, screen, full) == (40, 4, 16)
    assert "40 excluded fits, four screen fits and 16 primary fits" in "\n".join(lines)
    assert plan["primary"]["schedule"][1:3] == [16, 50]
    result = read(OUT/"A1_PRIMARY.json")["outcome"]
    rows = [line.split("|")[1:-1] for line in lines if line.startswith("|") and
            line.split("|")[1] not in ("Commands", "Pair") and not line.startswith("|---")]
    assert len(rows) == 80
    def interval(s, j):
        if not s:
            return "—"
        m, lo, hi = (s[field][j] for field in ("estimate", "lower", "upper"))
        return f"{m:.4f} [{lo:.4f}, {hi:.4f}]".replace("-", "−")
    def key(x, y):
        return f"{0 if x=='Smooth' else x}-{0 if y=='Unlimited' else y}"
    for j in (0, 1):
        assert interval(result["lead"], j) in lines[6]
        section = rows[30*j:30*(j+1)]
        assert {key(*row[:2]) for row in section} == set(result["table"])
        for world, rate, *values in section:
            record = result["table"][key(world, rate)]
            assert values == [interval(record.get(f), j) for f in ("saving", "above_smooth", "lookup")]
            best = max((1, 2, 3, 4, 0), key=lambda b: result["table"][key(world,b)]["saving"]["estimate"][j])
            assert best == 1
    for i, (row, null) in enumerate(zip(rows[60:], result["null"], strict=True), start=1):
        assert row == [str(i), interval(null, 0), interval(null, 1), "Yes" if null["both_positive"] else "No"]
    assert sum(row[-1]=="Yes" for row in rows[60:]) == result["null_calls"] == 1


def test_v37_c_and_a1_links():
    claims = read(ROOT/"docs/theory/CLAIMS.json")["claims"]
    for name in ("G-V37-C-1", "G-V37-A-1"):
        row, = [item for item in claims if item["id"] == name]
        assert sha(ROOT/row["source_file"]) == row["source_sha256"]
        for doc in ("docs/exchange/README.md", "docs/theory/READING_INTENT.md", "FINDINGS.md"):
            assert row["allowed_wording"] in (ROOT/doc).read_text(encoding="utf-8")
