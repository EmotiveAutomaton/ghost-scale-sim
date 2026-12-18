from . import diary


def pairs(f, days=0, partner=False):
    ok = f.id.eq(f.id.shift()) & f.day.diff().between(0, days)
    if partner:
        kind = f[diary.PARTNERS].bfill(axis=1).iloc[:, 0]
        ok &= kind.eq(kind.shift())
    return ok
