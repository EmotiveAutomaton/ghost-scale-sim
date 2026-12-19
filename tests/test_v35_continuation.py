"""Portable verification of the continuation, independent of the private queue."""
from pathlib import Path

from runners.report_v35_continuation import HERE, FIRST, checked
from ghostscale.validation.soundingline.v35.protocol import digest, read


def test_continuation():
    batch = read(HERE/"BATCH_1.json")
    assert batch["verified"] == list(FIRST)
    assert all(digest(p) == h for p,h in batch["files"].items())
    assert batch["failed_pilot"]["charge"] > 0
    assert not (HERE/"pricing_CELLS.json").exists()
    for job in FIRST:
        evidence = checked(job)
        assert evidence["rows"]
        assert evidence["opportunities"]["enriched"] >= .25
        assert all(digest(p) == h for p,h in batch["failed_pilot"]["pins"].items())


def test_controls_and_reconstruction():
    from importlib import import_module
    for job in FIRST:
        module = import_module("ghostscale.validation.soundingline.v35."+job)
        assert module.controls()
        assert module.verify(checked(job))


def test_portable_files():
    import re
    for path in Path("docs/versions/v35-search-and-control").glob("*CONTINUATION*.md"):
        for link in re.findall(r"\]\(([^)]+)\)",path.read_text(encoding="utf-8")):
            if not link.startswith("https:"):
                assert (path.parent/link).is_file()
