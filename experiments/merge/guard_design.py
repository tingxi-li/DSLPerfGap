"""K4b. Schedules, site scopes and guard intervention independent of timings."""
from random import Random

from .build import HERE
from .design import read

SITES=HERE/"guard_sites.csv"
IMAGES=HERE/"guard_requests.csv"
MODELS=("resnet","bit","unet")
COUNTS=dict(resnet=53,bit=49,unet=51)
SIDE=dict(resnet=224,bit=448,unet=32)
BATCH=(1,8)
LIMIT=512
REPS=7
POS=2920
ARMS=("old","aa","new","reset","pin","l_old","l_aa","l_new")
FULL=ARMS+("stock","first","focus","control","omit")
PAIRS=(("old","aa"),("old","new"),("old","reset"),("old","pin"),("new","reset"),
       ("new","pin"),("l_old","l_aa"),("l_old","l_new"))
DEPLOY=PAIRS+(("old","first"),("old","focus"),("old","control"),("old","omit"),
              ("control","focus"),("omit","new"),("reset","new"),
              ("stock","old"),("stock","new"),("stock","l_old"),("stock","l_new"))
PHASES={"evict":31,"repeat":31,"full":21}


def grid(k):
    sizes=[(SIDE[k],SIDE[k])]
    if k!="unet":
        sizes.extend((160,w) for w in (191,192,193))
    if k=="resnet":
        sizes.append((288,288))
    out=[]
    for h,w in sizes:
        for b in BATCH:
            out.append(dict(model=k,index=len(out),height=h,width=w,batch=b,stress=int(h!=w)))
    return out


def ids(r,b,j):
    x=list(range(3925))
    Random(41129).shuffle(x)
    i=POS+max(BATCH)*(r*REPS+j)
    return x[i:i+b]


def noise(r,j):
    return 6985191+1234*r+j


def seed(k,r):
    return 28869121+305063*r+MODELS.index(k)*333


def order(k,r):
    x=grid(k)
    Random(seed(k,r)).shuffle(x)
    return x


def requests(q,r):
    x=list(range(REPS))
    Random(seed(q["model"],r)+1003*(q["index"]+1)).shuffle(x)
    return x


def label(k,rows):
    assert len(rows)==COUNTS[k]==len({t["name"] for t in rows})
    minimum=min(t["span"] for t in rows)
    if k=="unet":
        focus=[t["site"] for t in rows if t["span"]<LIMIT]
        pin=[t["site"] for t in rows if t["span"]==LIMIT]
        assert len(focus)==15 and len(pin)==7
    else:
        focus=[t["site"] for t in rows if t["span"]==minimum]
        assert len(focus)==5
        pin=focus if minimum<=560 else []
    ctrl=[t["site"] for t in rows if t["site"] not in focus][:len(focus)]
    assert len(ctrl)==len(focus)
    for t in rows:
        i=t["site"]
        t.update(focus=int(i in focus),pin=int(i in pin),control=int(i in ctrl),warp=int(t["span"]<LIMIT))
    return rows


def use(site,arm):
    """Return endpoint and block size, including the two edited all-new graphs."""
    if arm.startswith("l_"):
        return ("l_old" if arm=="l_aa" else arm),0
    if arm=="stock":
        return arm,0
    new=(arm in ("new","pin","reset") or (arm=="first" and not site["site"])
         or (arm in ("control","focus") and site[arm]) or (arm=="omit" and not site["focus"]))
    bx=32 if new and ((site["warp"] and arm!="reset") or (arm=="pin" and site["pin"])) else 512
    return ("new" if new else "old"),bx


def sites(q):
    raw=read(SITES)
    target=[x for x in raw if x["model"]==q["model"] and int(x["index"])==q["index"]]
    out=[{k:(v if k in ("model","name","shape") else float(v) if k=="eps" else int(v))
          for k,v in x.items()} for x in target]
    assert out==label(q["model"],[x.copy() for x in out])
    assert [t["site"] for t in out]==list(range(COUNTS[q["model"]]))
    assert all(all(t[k]==v for k,v in q.items()) for t in out)
    return out


def inputs(k,r):
    a=[t for t in read(IMAGES) if t["model"]==k and int(t["run"])==r]
    out={}
    for q in grid(k):
        for j in range(REPS):
            t,=[t for t in a if int(t["index"])==q["index"] and int(t["request"])==j]
            assert t["source"]==" ".join(map(str,ids(r,q["batch"],j))) if k!="unet" else (
                t["source"]==str(noise(r,j)))
            assert len(t["sha"])==64
            out[q["index"],j]=t
    assert len(a)==len(out)
    return out
