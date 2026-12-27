"""Frozen second image sample and crossed RPN contrasts for torchvision #8925."""
import argparse
from itertools import product
import random

from .build import HERE
from .design import read
from .nms_assets import AVAILABLE, BASE, SHARDS, priority, sha, verify
from .nms_cases import DEFAULTS, PAIRS, scope_arm
from .nms_design import Comparison, labels
from .stats import write_csv

PR = 8925
MODEL = "faster"
LOW, HIGH = 1000, 4000
THRESHOLD = DEFAULTS[MODEL][0]
assert DEFAULTS[MODEL] == (.05,LOW)
Q = Comparison("p8925", *PAIRS[PR], PR)
LOCAL_ARMS = (*labels([Q]), "stock")
SITES = ("rpn", "roi")
FULL_ARMS = {k: (k,k) for k in LOCAL_ARMS}
FULL_ARMS.update({scope_arm(PR,s):tuple(Q.new if p==s else Q.old for p in SITES) for s in SITES})
SCOPES = {"all": Q, **{s:Comparison(Q.name, Q.old, scope_arm(PR,s), PR) for s in SITES}}
IMAGES = HERE/"nms_cap_images.csv"
N_IMAGES = 36
BOXES = ("actual", "public")
SCORES = ("actual", "random")
GROUPS = ("actual", "shuffled", "five", "ten", "eighty")
REAL = ("actual",)*3
CELLS = tuple(product(BOXES, SCORES, GROUPS))


def sample():
    """Continue the existing ordering and check the original prefix exactly."""
    import pyarrow.parquet as pq
    from PIL import Image
    index = {}
    for name, key in SHARDS:
        assert sha(BASE/name) == key
        for j, row in enumerate(pq.read_table(BASE/name,columns=["image_id","height","width"]).to_pylist()):
            number = int(row["image_id"])
            assert number not in index
            index[number] = name,j,row["height"],row["width"]
    assert len(index) == 4952
    ordered = sorted(index,key=priority)
    assert ordered[:AVAILABLE] == [int(t["image_id"]) for t in verify()[1]]
    selected = ordered[AVAILABLE:AVAILABLE+N_IMAGES]
    root = BASE/"images"
    root.mkdir(exist_ok=True)
    for name,_ in SHARDS:
        pos = {index[k][1]:k for k in selected if index[k][0]==name}
        j = 0
        for chunk in pq.ParquetFile(BASE/name).iter_batches(batch_size=32,columns=["image"]):
            for obj in chunk.column(0):
                if j in pos:
                    dest = root/f"{pos[j]}.jpg"
                    content = obj.as_py()["bytes"]
                    if dest.exists():
                        assert dest.read_bytes()==content
                    else:
                        dest.write_bytes(content)
                j += 1
    for i, number in enumerate(selected):
        slot = AVAILABLE+i
        name, row, h, w = index[number]
        file = root/f"{number}.jpg"
        with Image.open(file) as im:
            assert im.size==(w,h)
            im.verify()
        yield dict(slot=slot,run=i%3,request=i//3,role="measurement",image_id=number,
                   priority=priority(number),height=h,width=w,source=name,row=row,
                   file=file.name,sha256=sha(file))


def images():
    old = verify()[1]
    rows = read(IMAGES)
    assert len(rows) == N_IMAGES
    for field in ("sha256","image_id","file","priority"):
        assert len({t[field] for t in old+rows}) == AVAILABLE+N_IMAGES
    assert [t["priority"] for t in old+rows] == sorted(priority(t["image_id"]) for t in old+rows)
    for i, t in enumerate(rows):
        assert (int(t["slot"]),int(t["run"]),int(t["request"]))==(i+AVAILABLE,i%3,i//3)
        assert t["priority"]==priority(t["image_id"]) and t["role"]=="measurement"
        assert t["file"]==t["image_id"]+".jpg"
    return rows


def seed(r):
    assert r in range(3)
    return 882905 + 109*r


def generator_seed(slot):
    return 894575 + 111*int(slot)


def requests(r, smoke):
    group = [verify()[1][r]] if smoke else [v for v in images() if int(v["run"])==r]
    assert len(group)==(1 if smoke else 12)
    jobs = list(product(group,(LOW,HIGH)))
    random.Random(seed(r)+79).shuffle(jobs)
    return jobs


def phase(cell):
    return "rpn" if cell==REAL else "rpn-"+"-".join(cell)


def settings(cap):
    assert cap in (LOW,HIGH)
    return {**{phase(t):t for t in (CELLS if cap==HIGH else (REAL,))}, "roi":REAL}


def edges():
    """Directed elementary interventions with the two other factors unchanged."""
    for cell in CELLS:
        for i, name in enumerate(("boxes","scores","groups")):
            target = (BOXES, SCORES, GROUPS)[i]
            k = target.index(cell[i]) + 1
            if k < len(target):
                dest = list(cell)
                dest[i] = target[k]
                yield name, phase(cell), phase(tuple(dest))


def differences():
    for scope in SCOPES:
        yield "cap", (LOW, "full", scope), (HIGH, "full", scope)
    yield "cap", (LOW, "rpn", "site"), (HIGH, "rpn", "site")
    for name, a, b in edges():
        yield name, (HIGH, a, "site"), (HIGH, b, "site")


def num_effects():
    return sum(len(settings(c))+len(SCOPES) for c in (LOW,HIGH))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write",action="store_true",help="Initialize the fixed sample once")
    args = cli.parse_args()
    rows = list(sample())
    if args.write:
        if IMAGES.exists():
            raise FileExistsError(IMAGES)
        write_csv(IMAGES,rows)
    assert images()==[{k:str(v) for k,v in row.items()} for row in rows]
    print("Checked new images",len(rows),"after",AVAILABLE,"previous unique IDs and image files.")
    print("Effect summaries",num_effects(),"matched contrasts",len(list(differences())))
