"""Fixed link between a measured first site and the one/all arms in J through M."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

from . import backend_design as lm,flat_design as flat,guard_design as guard,score_path_design as scores
from . import score_fp_design as fp,zoo_design as zoo
from .design import read
from .graph_report import by
from .stats import data

NAMES={"zoo_replay":"J","flat":"K","guard":"K","score_path":"K","score_fp":"K","gat":"L","backend":"M"}
ZOO={3:"BERT",10:"T5",159:"SSD",167:"YOLO-11",171:"YOLO-12"}


@dataclass(frozen=True)
class Context:
    study:str
    key:str
    model:str
    pr:int
    index:int
    sites:int
    scope:str
    geometry:str
    dtype:str
    local:str
    forward:str
    local_inputs:int
    requests:int
    prefix:str=""
    placement:str=""
    batch:int=1
    active:int=1
    timer:str="events"
    size:int=0

    @property
    def case(self):
        return "-".join(map(str,(self.study,self.key,self.index,self.pr)))

    def arms(self,site):
        labels=("old","aa","new") if site or self.sites==1 else ("old","aa","first","new")
        return tuple(self.prefix+k for k in labels)

    def match(self,t):
        if self.study=="zoo_replay":
            return int(t["batch"])==self.batch and int(t["size"])==self.size
        if self.study=="flat":
            return (int(t["batch"]),t["dtype"],t["layout"])==(self.batch,self.dtype,self.placement)
        return int(t["index"])==self.index

    def use(self,t,site):
        if site and self.study in ("flat","guard"):
            return int(t["slot"])==0
        if site and self.study=="zoo_replay":
            return int(t["site"])==0 and int(t["copies"])==1
        return True


def scopes():
    for i in zoo.MODELS:
        for j,(b,s) in enumerate(zoo.menu(i)):
            yield Context("zoo_replay",str(i),ZOO[i],11053,j,zoo.SITES[i],"decoder" if i==10 else "network",
                          str(s),zoo.DTYPE[i],"site","model",1,7,batch=b,size=s,timer="host")
    for k in flat.MODELS:
        for j,(t,b,a) in enumerate(product(flat.DTYPES,flat.BATCHES,("native","packed"))):
            yield Context("flat",k,k,107287,j,len(flat.all_sites(k)),"network",str(flat.PIXELS[k]),
                          t,"single","full",1,7,placement=a,batch=b)
    for k in guard.MODELS:
        for t in guard.grid(k):
            yield Context("guard",k,k,46170,t["index"],guard.COUNTS[k],"network",
                          f'{t["height"]}x{t["width"]}',"fp32","evict","full",1,7,batch=t["batch"],
                          placement="stress" if t["stress"] else "square")
    for study,design in (("score_path",scores),("score_fp",fp)):
        for k in scores.MODELS:
            for t in design.grid(k):
                for tag,p in scores.TEXT.items():
                    yield Context(study,k,k,p,t["index"],t["layers"],t["mode"],f'{t["n"]}/{t["q"]}',
                                  t["dtype"],"operator","full",3,3,prefix=tag+"_",placement="eager")
    for i,b in enumerate((1,8,64,256)):
        yield Context("gat","cora","Cora",43354,i,12,"adapted","2708x"+str(b),"fp32",
                      "ptr","csr",1,1,batch=b,placement="csr",timer="host")
    for k in lm.MODELS:
        for t in lm.grid(k):
            yield Context("backend",k,k,t["pr"],t["index"],t["layers"],t["mode"],f'{t["n"]}/{t["q"]}',
                          t["dtype"],"local","full",5,5,placement="paged",active=t["active"])


def menu():
    z=list(scopes())
    assert len({t.case for t in z})==len(z)==314 and sum(t.active for t in z)==300
    assert len({t.pr for t in z})==8
    assert len({(t.model,t.pr,t.geometry,t.dtype) for t in z if t.study.startswith("score")})==152
    return z


@lru_cache(maxsize=3)
def timings(root,study,key,r):
    rows=data(root/study/f"{key}-{r}.jsonl.gz")
    return [t for t in rows if t["kind"]=="time"]


def timed(root,c,r,site):
    phase=c.local if site else c.forward
    tests=[t for t in timings(root,c.study,c.key,r) if t["phase"]==phase and c.match(t) and c.use(t,site)]
    n=c.local_inputs if site else c.requests
    assert len(tests)==len({t.get("request",0) for t in tests})==n,(c,r,site,len(tests))
    for test in tests:
        assert test["run"]==r and test["inner"]==1
        if c.study=="backend":
            assert test["pr"]==c.pr
        if c.study=="gat":
            assert test["prep"]==("evict" if site else "synchronized")
        arms=c.arms(site)
        samples={a.removeprefix(c.prefix):test["samples"][a] for a in arms}
        if c.sites==1 and not site:
            samples["first"]=samples["new"]
        assert all(len(v)==len(test["order"]) and min(v)>0 for v in samples.values())
        yield test.get("request",-1),samples


@lru_cache(maxsize=8)
def observed(path):
    table=read(path)
    fields=tuple(k for k in ("model","entry") if k in table[0])
    return fields,by(table,fields)


def validation(dest,c):
    def query(table):
        keys,parts=observed(dest/(table+".csv"))
        return [x for x in parts[tuple(c.key for _ in keys)] if c.match(x)]
    if c.study=="zoo_replay":
        q=query("zoo_checks")
        assert len(q)==3*c.requests and all(int(z["valid"]) for z in q)
        # Any failing local launch invalidates the underlying J3b analysis.
        return True,True,True
    if c.study=="gat":
        q=query("gat_cells")
        out=[]
        for phase,clock in ((c.local,"replay"),(c.forward,"wall")):
            rows=[t for t in q if t["phase"]==phase and t["clock"]==clock]
            assert len(rows)>1
            out.append(all(int(v["valid"]) for v in rows))
        return out[0],out[1],out[1]
    checks=query(c.study+"_checks")
    local_names=c.arms(True)
    full_names=c.arms(False)
    n=3*c.local_inputs
    if c.study=="flat":
        local=[t for t in query("flat_signatures") if int(t["slot"])==0]
        assert all(t["first"]=="0" for t in local)
        forward=checks
        assert len(local)==n
    elif c.study=="guard":
        local=[v for v in checks if v["slot"]=="0" and v["arm"] in local_names]
        assert len(local)==n*len(local_names)*3
        forward=[v for v in checks if v["slot"]=="-1"]
    else:
        local=[v for v in checks if v["phase"]==c.local and v["arm"] in local_names]
        assert len(local)==n*len(local_names)
        forward=[v for v in checks if v["phase"]==c.forward]
    def passes(arm):
        tags=[c.prefix+name for name in ("old","aa",arm)]
        assert set(tags)<=set(full_names)
        q=[x for x in forward if x["arm"] in tags]
        assert len(q)==3*c.requests*3
        assert len({(x["run"],x["request"],x["arm"]) for x in q})==len(q)
        return all(int(v["valid"]) for v in q)
    return all(int(v["valid"]) for v in local),passes("first"),passes("new")
