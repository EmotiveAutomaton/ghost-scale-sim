"""This is a demonstration in a made world, not evidence about people."""
import pytest
from runners import resume_v37 as r


def test_transient_status_contention(monkeypatch):
    attempts=[]
    monkeypatch.setattr(r.time,"sleep",lambda x:None)
    def replace(path,data):
        attempts.append((path,data))
        if len(attempts)<3:
            raise PermissionError("in use")
    r.stable("STATUS.json",dict(complete=31),writer=replace)
    assert attempts==[("STATUS.json",{"complete":31})]*3
    def corrupted(path,data):
        raise ValueError("refuse")
    with pytest.raises(ValueError,match="refuse"):
        r.stable("status",{},writer=corrupted)


def test_still_busy(monkeypatch):
    monkeypatch.setattr(r.time,"sleep",lambda x:None)
    def blocked(path,data):
        raise PermissionError("busy")
    with pytest.raises(PermissionError):
        r.stable("status",{},writer=blocked)
