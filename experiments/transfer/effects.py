"""Paired-block estimands. Order statistics precede envelopes and decisions."""
from collections import Counter
from dataclasses import dataclass
from math import comb
from pathlib import Path
import numpy as np

from .design import (CASES, BLOCKS, WIDTH, SPLIT, ROUNDS, ORDERS, SCOPES, arms,
                     spec, pairs, write)
from .records import TABLES, identity, collect

GAIN=1/1.10
LOSS=1.20
GOOD="support"
BAD="refute"
MAYBE="unresolved"
NA="invalid"
CHECKS=(GOOD,BAD,MAYBE,NA)


def together(*results):
    assert results and all(x in CHECKS for x in results)
    return next((x for x in (NA,BAD,MAYBE,GOOD) if x in results))


def either(x,y):
    if NA in (x,y):
        return NA
    return next(v for v in (GOOD,MAYBE,BAD) if v in (x,y))


@dataclass(frozen=True)
class Estimate:
    mean: float
    lo: float
    hi: float

    def above(self,threshold):
        return GOOD if self.lo>threshold else (BAD if self.hi<=threshold else MAYBE)

    def below(self,threshold):
        return GOOD if self.hi<threshold else (BAD if self.lo>=threshold else MAYBE)

    def parity(self):
        if self.lo>=GAIN and self.hi<=1.10:
            return GOOD
        return BAD if self.hi<GAIN or self.lo>1.10 else MAYBE

    def label(self):
        if self.above(LOSS)==GOOD:
            return "loss"
        if self.below(GAIN)==GOOD:
            return "gain"
        if self.parity()==GOOD:
            return "parity"
        return "other"


def controls(k,panel):
    if k in WIDTH:
        return [("always","base"),("always","new"), ("w32","w1"),("w4","w32"),
                ("w4","p4"),("w1","p1"),("p4","w32"),("p1","w32"),
                ("w4","w1"),("p4","p1")]
    if k=="goai":
        return []
    if panel=="legacy":
        return [("y32","y2"),("y32","idle2"),("idle2","y2")]
    return [("y8","y1"),("y8","idle1"),("idle1","y1"),("y2","y1"),
            ("y4","y1"),("y4","y2"),("y8","y4")]


def ratios(k,panel):
    return [("aa","old"),("new","base")]+controls(k,panel)


def parameter_key(u,v):
    return u+"/"+v


def bounds(arr):
    """Shape [process, parent, block]. Process 0 contributes no tails."""
    assert arr.shape[0]==3 and arr.shape[1] in {1,2} and arr.shape[2]==BLOCKS
    assert np.isfinite(arr).all()
    data=np.sort(arr,axis=2)
    loc=data[:,:,BLOCKS//2]
    res=dict(screen=float(loc[0].mean()), process1=float(loc[1].mean()), process2=float(loc[2].mean()),
             mean=float(loc[1:].mean()), tails=int(2*data[1:].shape[0]*data.shape[1]))
    for method,d in ORDERS:
        res[method+"_lo"]=float(data[1:,:,d-1].min())
        res[method+"_hi"]=float(data[1:,:,-d].max())
    return res


def get(row,method):
    return Estimate(row["mean"],row[method+"_lo"],row[method+"_hi"])


class Panel:
    """One change and one preparation, with no sharing of timings across changes."""
    def __init__(self,k,scope,values,marks):
        self.k=k
        self.scope=scope
        self.marks=marks
        self.spec=spec(k)
        self.history=identity(k)
        self.values=values
        self.record={}
        self.drift={}
        self.by_pair={}
        self.series={}
        self.measure()

    def add(self,t,metric,unit,arr):
        key=(t,metric,unit)
        assert key not in self.record
        self.record[key]=dict(**self.history,scope=self.scope,
                                 at="setting" if isinstance(t,int) else "pair",
                                 key=t,metric=metric,unit=unit,**bounds(arr))

    def measure(self):
        for t in self.spec:
            k,i=self.k,t["index"]
            data={}
            for a in arms(k,t["panel"]):
                arr=np.stack([self.values[k,r,self.scope,i,a] for r in ROUNDS])[:,None,:]
                self.add(i,a,"us",arr)
                data[a]=arr
            data["base"]=np.concatenate((data["old"],data["aa"]),axis=1)
            for u,v in ratios(k,t["panel"]):
                name=parameter_key(u,v)
                ratio=data[u]/data[v]
                delta=data[u]-data[v]
                self.add(i,name,"ratio",ratio)
                self.add(i,name,"delta_us",delta)
                data[name]=ratio
                if name=="aa/old":
                    for r in ROUNDS:
                        rate,shift=np.median(ratio[r]),np.median(delta[r])
                        self.drift[i,r]=dict(**t,scope=self.scope,process=r,rate=rate,shift=shift,
                                            valid=int(1/1.05<=rate<=1.05 or abs(shift)<2))
            self.series[i]=data
        for pair in pairs(k):
            key,a,b=(pair[x] for x in ("pair","a","b"))
            assert self.spec[a]["panel"]==self.spec[b]["panel"]
            data={}
            for name in self.series[a]:
                if name=="aa/old":
                    continue
                z=self.series[b][name]/self.series[a][name]
                data[name]=z
                self.add(key,name,"I" if "/" in name else "B_over_A",z)
            self.by_pair[key]=data
        names=(("scale_short","scale_long") if k in WIDTH else ("high",) if k in SPLIT else ())
        metric="w32/w1" if k in WIDTH else "y8/y1"
        for key in names:
            log_main=np.abs(np.log(self.by_pair["primary"][metric]))
            log_control=np.abs(np.log(self.by_pair[key][metric]))
            self.add(key,metric,"log_gap",log_main-log_control)

    def valid(self,indices):
        return all(self.drift[i,r]["valid"] for i in indices for r in (1,2))

    def target(self,p):
        """Protocol checks on the two confirmations only."""
        k=self.k
        a,b=p["a"],p["b"]
        tA,tB=self.spec[a],self.spec[b]
        for r in (1,2):
            if k in WIDTH:
                for i,t in ((a,tA),(b,tB)):
                    for arm in ("w1","w4","w32","p1","p4"):
                        meta=self.marks[k,r,i,arm]
                        w,s=meta["width"],meta["slot"]
                        if t["m"]>=131072:
                            fraction=min(w,t["length"])/s
                            if not (meta["blocks"]==512 and meta["total"]==t["m"]*t["length"]
                                    and meta["hits"]/meta["possible"]==fraction):
                                return False
            if k in SPLIT and p["pair"] in ("primary","fixed_work","fixed_steps"):
                low,high,idle=("y1","y8","idle1") if tB["panel"]=="main" else ("y2","y32","idle2")
                y0,y1,sham=[self.marks[k,r,b,u] for u in (low,high,idle)]
                require=16 if low=="y1" else 8
                if not (y0["blocks"]==sham["blocks"]==require and y1["blocks"]==128 and
                        y1["sms"]>=2*max(sham["sms"],y0["sms"])):
                    return False
                if min(self.marks[k,r,a,u]["sms"] for u in [low,high])<108*.90:
                    return False
        return True

    def criterion(self,p,method,extra=False):
        k=self.k
        a,b,key=p["a"],p["b"],p["pair"]
        ok=self.valid((a,b))
        target=self.target(p)
        def at(index,name,unit="ratio"):
            return get(self.record[index,name,unit],method)

        def effect(name):
            return at(key,name,"I")

        def up(i,name):
            result=at(i,name).above(LOSS)
            return together(result,at(i,name,"delta_us").above(2)) if extra else result

        def down(i,name):
            result=at(i,name).below(GAIN)
            return together(result,at(i,name,"delta_us").below(-2)) if extra else result

        def contrast(fn,i,name):
            return fn(i,name) if ok else NA

        def combined(*conditions):
            return together(*conditions) if ok else NA

        def intervention(*conditions):
            return combined(*conditions) if target else NA

        def flip(metric):
            a_to_b=combined(down(a,metric),up(b,metric))
            b_to_a=combined(up(a,metric),down(b,metric))
            return either(a_to_b,b_to_a)

        def put(name,e):
            row[name]=e.mean
            row[name+"_lo"]=e.lo
            row[name+"_hi"]=e.hi

        row=dict(**self.history,pair=key,a=a,b=b,ma=self.spec[a]["m"],la=self.spec[a]["length"],
                 mb=self.spec[b]["m"],lb=self.spec[b]["length"],scope=self.scope,method=method,
                 absolute=2 if extra else 0,stable=int(ok),target=int(target))
        native="new/base"
        for i,label in ((a,"A"),(b,"B")):
            put("native_"+label,at(i,native))
            put("delta_"+label,at(i,native,"delta_us"))
            row["endpoint_"+label]=at(i,native).label() if ok else NA
        put("native_I",effect(native))
        put("old_BA",at(key,"base","B_over_A"))
        put("new_BA",at(key,"new","B_over_A"))
        row.update(native_A_gain=contrast(down,a,native),native_B_gain=contrast(down,b,native),
                   native_A_loss=contrast(up,a,native),native_B_loss=contrast(up,b,native),
                   reversal=flip(native))

        if k=="goai":
            if key=="primary":
                b_ratio=at(b,native)
                row["native_prediction"]=combined(GOOD if b_ratio.hi<=LOSS else
                                                   BAD if b_ratio.lo>LOSS else MAYBE)
            return row

        expected_I=(effect(native).above(LOSS) if k in WIDTH else effect(native).below(1/LOSS))
        row["native_direction"]=combined(expected_I)
        row["native_sign"]=combined(effect(native).above(1) if k in WIDTH else effect(native).below(1))
        if k in WIDTH:
            always="always/base"
            put("forced_B",at(b,always))
            put("guard_cost",at(b,"always/new"))
            row["always_flip"]=flip(always)
            row["always_prediction"]=combined(down(a,always),up(b,always),effect(always).above(LOSS))
            if key=="primary":
                if k in ("scx","ggml"):
                    row["guard_parity"]=combined(at(b,native).parity())
                    row["guard_removed"]=combined(up(b,always),up(b,"always/new"))
                    row["native_prediction"]=combined(expected_I,down(a,native),
                                                        row["guard_parity"],row["guard_removed"])
                else:
                    row["native_prediction"]=combined(expected_I,down(a,native),up(b,native))
            wide="w32/w1"
            rescue="w4/w32"
            put("wide_A",at(a,wide))
            put("wide_B",at(b,wide))
            put("wide_I",effect(wide))
            put("pack4_B",at(b,"w4/p4"))
            put("pack1_B",at(b,"w1/p1"))
            put("pad4_B",at(b,"p4/w32"))
            row["wide_test"]=intervention(up(b,wide))
            row["wide_response"]=intervention(effect(wide).above(LOSS))
            row["pack4"]=intervention(down(b,"w4/p4"))
            row["pack1"]=intervention(down(b,"w1/p1"))
            row["packing"]=intervention(row["pack4"],row["pack1"])
            row["component"]=intervention(row["wide_test"],row["wide_response"],down(b,rescue),effect(rescue).below(GAIN))
            row["component_sign"]=intervention(at(b,wide).above(1),effect(wide).above(1),
                                               at(b,rescue).below(1),effect(rescue).below(1))
            row["extended"]=intervention(row["component"],row["packing"])
        else:
            if key=="primary":
                A=[] if k=="foundry" else [down(a,native) if k=="ort" else at(a,native).parity()]
                row["native_prediction"]=combined(expected_I,down(b,native),*A)
            rescue,sham,idle=("y8/y1","y8/idle1","idle1/y1") if self.spec[a]["panel"]=="main" else (
                "y32/y2","y32/idle2","idle2/y2")
            put("sham_B",at(b,sham))
            put("idle_B",at(b,idle))
            row["sham_test"]=intervention(down(b,sham))
            row["idle_gain"]=intervention(down(b,idle))
            row["component"]=intervention(down(b,rescue),down(b,sham),effect(rescue).below(GAIN))
            row["component_sign"]=intervention(at(b,rescue).below(1),at(b,sham).below(1),effect(rescue).below(1))
        put("recover_A",at(a,rescue))
        put("recover_B",at(b,rescue))
        put("recover_A_us",at(a,rescue,"delta_us"))
        put("recover_B_us",at(b,rescue,"delta_us"))
        put("Q",effect(rescue))
        row["B_improves"]=intervention(down(b,rescue))
        row["interaction"]=intervention(effect(rescue).below(GAIN))
        if key=="primary":
            metric="w32/w1" if k in WIDTH else rescue
            checks=[]
            for control in (("scale_short","scale_long") if k in WIDTH else ("high",)):
                p0=next(q for q in pairs(k) if q["pair"]==control)
                gap=at(control,metric,"log_gap")
                put(control+"_log_gap",gap)
                verdict=intervention(gap.above(0)) if self.valid((p0["a"],p0["b"])) else NA
                row[control+"_prediction"]=verdict
                checks.append(verdict)
            row["specificity"]=together(*checks)
        return row


def primary(rows,scope="evict",method="joint",extra=0,pair="primary"):
    return [x for x in rows if x["scope"]==scope and x["method"]==method and x["absolute"]==extra and x["pair"]==pair]


def counts(rows, scopes=SCOPES):
    for scope in scopes:
        for method,d in ORDERS:
            for extra in (0,2):
                core=primary(rows,scope,method,extra)
                for f in ("L","G","L0"):
                    panels=[x for x in core if x["family"]==f]
                    assert len(panels)==(5 if f!="L0" else 1)
                    for group in ["planned","extra","fresh","without_sgl",*["omit_"+x["case"] for x in panels]]:
                        if group=="planned":
                            selected=panels
                        elif group.startswith("omit_"):
                            selected=[x for x in panels if x["extra"] and x["case"]!=group[5:]]
                        elif group=="without_sgl":
                            selected=[x for x in panels if x["extra"] and x["case"]!="sgl"]
                        else:
                            selected=[x for x in panels if x[group]]
                        if not selected:
                            continue
                        for field in ("native_direction","native_sign","native_A_gain","native_B_gain","native_B_loss",
                                      "native_prediction","reversal","always_prediction","always_flip","component",
                                      "component_sign","specificity","packing","extended","B_improves","interaction",
                                      "sham_test","idle_gain"):
                            if field not in selected[0]:
                                continue
                            hist=Counter(x[field] for x in selected)
                            yield dict(scope=scope, method=method, absolute=extra, family=f, group=group, field=field,
                                       changes=" ".join(x["case"] for x in selected),total=len(selected),
                                       **{c:hist[c] for c in CHECKS})


def estimate_all(timings,marks):
    effects=[]
    drift=[]
    evidence=[]
    single=[]
    for k in CASES:
        for scope in SCOPES:
            item=Panel(k,scope,timings,marks)
            effects.extend(item.record.values())
            drift.extend(item.drift.values())
            for p in pairs(k):
                for method,d in ORDERS:
                    for extra in (False,True):
                        evidence.append(item.criterion(p,method,extra))
            for t in spec(k):
                i=t["index"]
                row={**t,"scope":scope,"valid":int(item.valid([i]))}
                for name in arms(k,t["panel"]):
                    row[name+"_us"]=item.record[i,name,"us"]["mean"]
                for u,v in ratios(k,t["panel"]):
                    if u=="aa":
                        continue
                    c=parameter_key(u,v)
                    rate=get(item.record[i,c,"ratio"],"joint")
                    row[c]=rate.mean
                    row[c+"_lo"]=rate.lo
                    row[c+"_hi"]=rate.hi
                    row[c+"_delta_us"]=item.record[i,c,"delta_us"]["mean"]
                    row[c+"_state"]=rate.label() if row["valid"] else NA
                single.append(row)
    # Each directional tail for each run and reference. Joint rank count
    # does not increase when using the same interval at several margins.
    tails=sum(t["tails"] for t in effects)
    probs=[dict(method=method,rank_low=d,rank_high=BLOCKS+1-d,
                tails=tails,records=len(effects),
                one_tail=sum(comb(BLOCKS,i) for i in range(d))/2**BLOCKS)
           for method,d in ORDERS]
    for v in probs:
        v["union_bound"]=min(1,v["tails"]*v["one_tail"])
    assert tails<=200000 and probs[0]["union_bound"]<.05
    assert len(evidence)==106*2*len(SCOPES)*len(ORDERS)
    return dict(effects=effects,drift=drift,evidence=evidence,settings=single,
                primary=primary(evidence),summary=list(counts(evidence)),tails=probs)


def generate(base=TABLES):
    archives,traces,timings,marks=collect()
    results=estimate_all(timings,marks)
    out=dict(runs=archives,probes=traces,**results)
    for name,rows in out.items():
        write(base/(name+".csv"),rows)
    print("Audited files",len(archives),"samples",sum(z["samples"] for z in archives))
    print("Multiplicity",results["tails"][0])
    print("Quality",Counter(t["valid"] for t in results["drift"]))
    for x in results["primary"]:
        print(x["case"],"%5.3f %5.3f %5.3f" %(x["native_A"],x["native_B"],x["native_I"]),
              *[x.get(name,"-") for name in ("native_prediction","reversal","component","packing","specificity")])
    return out


if __name__=="__main__":
    from argparse import ArgumentParser
    ap=ArgumentParser()
    ap.add_argument("--out",type=Path,default=TABLES)
    generate(ap.parse_args().out)
