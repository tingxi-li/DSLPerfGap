"""N. Deduplicated union of measured CI tests, performance menus and I holdouts."""
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import product
from random import Random

from .build import HERE
from .design import read
from .ggml_design import inputs,path
from .stats import write_csv
from .suite_evidence import FIELDS,TOP,RMS,read_all,verify
from .topk_design import route

PHASES=("direct","graph")
ARMS=("old","aa","new")
PLANS={TOP:711,RMS:84}
TABLE=HERE/"suite_grid.csv"
MENUS=("ci","perf","union","held")
FEATURES=("minimum","maximum","extremes","boundary","path")


def config(row):
    return tuple(int(row[k]) for k in FIELDS[:-1])+(float(row["eps"]) if row["eps"]!="" else 0.,)


def records(p):
    rows=verify(read_all())
    raw=[x for x in rows if int(x["pr"])==p and (p==TOP or x["dtype"]=="bf16")]
    ci=defaultdict(list)
    for r in raw:
        ci[config(r)].append(int(r["record"]))
    if p==TOP:
        assert len(ci)==528 and len(raw)==533
        assert sum(int(r["ties"]) for r in raw)==166 and sum(int(r["inf"]) for r in raw)==6
        assert len({k[:5] for k in ci})==372
    else:
        full={(n,5,4,3,0,0,0,v,0,e) for n,v,e in product((64,1025,33,132,260),(0,1),(0,1e-6,1e-4,.1,10))}
        more={(n,3,2,1,0,0,0,0,0,1e-6) for n in (127,128,512,1024,2048,2816,4096,8192,16385)}
        assert set(ci)==full|more|{(64,5,4,3,0,0,0,0,1,1e-6)} and len(raw)==60
    return ci


def grid(p):
    ci=records(p)
    original={tuple(r[k] for k in FIELDS[:5])+(0,0,0,0,0. if p==TOP else 1e-6):r
              for r in inputs(p) if r["core"] or r["repo"] or r["public"]}
    assert len(original)==(187 if p==TOP else 24)
    # The anchor comes first. Tie-breaking for other cases is independent
    # of runtime: original index for its menu, log order for additional CI cases.
    all_cases=list(dict.fromkeys([*original,*ci]))
    assert len(all_cases)==PLANS[p]
    for i,k in enumerate(all_cases):
        n,m,y,z,top,ties,inf,view,inplace,eps=k
        a=original.get(k,{})
        ix=ci.get(k,[])
        dev=a.get("dev",0)
        assert bool(dev)==(i==0)
        width,h,j,l=[t//(2 if view else 1) for t in (n,m,y,z)]
        r=h*j*l
        assert r>0 and width>0
        held=int(bool(a.get("core")) and not dev)
        perf=int(bool(a.get("repo")))
        assert not held or not ix and not perf and not dev
        assert (p==TOP and 1<=top<=width and not view and not inplace or
                p==RMS and not top and not ties and not inf and not view*inplace)
        before=route(width,r,"old") if p==TOP else "rms"
        after=path(p,width,r,1,top)
        assert p!=TOP or after==route(width,r)
        yield dict(pr=p,index=i,**dict(zip(FIELDS,k)),ci=int(bool(ix)),ci_n=len(ix),
                   ids=" ".join(map(str,ix)),perf=perf,perf_n=a.get("repo",0),
                   union=int(bool(ix or perf)),held=held,dev=dev,public=a.get("public",0),
                   prior=a.get("index",-1),rows=r,span=width,width=width,size=r*width,old=before,stratum=after)


def design():
    rows=[v for p in PLANS for v in grid(p)]
    for p in PLANS:
        chosen=[v for v in rows if v["pr"]==p]
        values=tuple(sum(z[a] for z in chosen) for a in ("ci","ci_n","perf","perf_n","union","held","dev","public"))
        assert values==((528,533,171,173,695,16,1,0) if p==TOP else (60,60,4,4,64,16,1,6)),values
    return rows


def check():
    rows=design()
    stored=read(TABLE)
    for x,v in zip(rows,stored,strict=True):
        assert {k:str(y) for k,y in x.items()}==v
    return rows


def ordering(dev,pool):
    """The rules of design.rank_grid, with precomputed positions for large menus."""
    small=sorted(pool,key=lambda v:(v["size"],v["index"]))
    large=sorted(pool,key=lambda v:(-v["size"],v["index"]))
    lo={v["index"]:i for i,v in enumerate(small)}
    hi={v["index"]:i for i,v in enumerate(large)}
    extremes=[]
    used=set()
    for j in range(len(pool)):
        chosen=next(v for v in (small if j%2==0 else large) if v["index"] not in used)
        extremes.append(chosen)
        used.add(chosen["index"])
    def key(v):
        i,w=v["index"],v["width"]
        delta=min(abs(2**j-w) for j in (w.bit_length()-1,w.bit_length()))
        return (0 if delta==1 and w>=7 else 1 if w%8 else 2 if not delta else 3,
                min(lo[i],hi[i]),lo[i])
    boundary=sorted(pool,key=key)
    seen={dev["stratum"]}
    leading,others=[],[]
    for z in extremes:
        (others if z["stratum"] in seen else leading).append(z)
        seen.add(z["stratum"])
    plans=(small,large,extremes,boundary,leading+others)
    return {k:[t["index"] for t in s] for k,s in zip(FEATURES,plans,strict=True)}


def seed(p,r):
    return 961340+p*7+r


def sequence(p,r):
    v=list(grid(p))
    Random(seed(p,r)).shuffle(v)
    return v


def draw(q,r):
    # Same random permutations across k and ties for the same tensor extent.
    # The second independent shuffle in the infinity cases is intentional.
    ticket=[q["pr"],q["n"],q["m"],q["y"],q["z"],r,7702]
    return int(sha256(str(ticket).encode("ascii")).hexdigest()[:14],16)


if __name__=="__main__":
    write_csv(TABLE,design())
    print(Counter(x["pr"] for x in check()))
