"""A small local sweep, the <=6 guard and the three published model dimensions."""


def grid():
    rows = []
    for h, inner in [(128, 64), (128, 128), (128, 256), (128, 512),
                     (256, 128), (512, 128), (1024, 512), (2048, 1024)]:
        for m in ((1, 8, 24, 25) if inner == 128 and h in (128, 512) else (1, 8)):
            rows.append((m, h, inner, 8, 2))
    # DeepSeek-V3 expert dimensions at TP=8 in the release, no EP.
    for m in (1, 8, 64):
        rows.append((m, 7168, 256, 256, 8))
    assert len(set(rows)) == 23
    return [dict(index=i, m=m, h=h, inner_width=n, e=e, top=t) for i, (m,h,n,e,t) in enumerate(rows)]


def phases(row):
    if row["inner_width"] == 64:
        return ("released", "adjusted")
    return ("up", "module")
