"""Compare library and historical baselines. Recover matched #952 tile interventions."""
from statistics import mean,median

from .build import RESULTS
from .graph_report import by,ROOT
from .reduction_report import checked_groups
from .stats import data,lower_rank,median_indices,write_csv

TILES=("k1n512","k4n512","k16n512","k64n512","k128n256")
PAIR_COUNT=242*3+28*2+52*(3+3*len(TILES))
RANK=lower_rank(31,PAIR_COUNT*2*2*2)
assert (PAIR_COUNT*8,RANK)==(13744,4)
z=sorted(median_indices(31))
assert [z[i] for i in (249,250,9749,9750)]==[10,10,20,20]
CONFIG=("pr","index","dtype","pattern","shape","phase","m","n","k","prep")


def cells(raw):
    arm_names={"old","aa","new","torch"}
    launch={}
    for t,checks in checked_groups(raw):
        if t["kind"]=="grid":
            launch=t
        if checks is None:
            continue
        entry={k:t.get(k) for k in CONFIG}
        extra={}
        expected=arm_names
        if t["phase"]=="noninner":
            expected=arm_names|{"heuristic",*TILES}
            assert all(launch[k]==t[k] for k in ("m","n","k"))
            extra=dict(ctas=launch["ctas"],**launch["meta"])
        assert checks.keys()==expected
        yield dict(**entry,run=t["run"],checks=checks,samples=t["samples"],**extra)


def stable(q):
    if not all(q["checks"][k] for k in ("old","aa")):
        return False
    a=q["samples"]
    m=median(b/x for x,b in zip(a["old"],a["aa"]))
    return 1/1.05<=m<=1.05 or abs(median(b-x for x,b in zip(a["old"],a["aa"])))<2


def label(lo,hi):
    return "gain" if hi<1/1.10 else "loss" if lo>1.2 else "other"


def compare(group,target,refs,allow=True):
    a,b,c=group
    ready=allow and all(all(t["checks"][k] for k in (*refs,target)) for t in group)
    valid=ready and stable(b) and stable(c)
    if not valid:
        state="unstable" if ready else "invalid"
        return dict(valid=0,label=state,strict=state,alarm=0)
    series=[[sorted(y/x for x,y in zip(t["samples"][base],t["samples"][target]))
             for t in group] for base in refs]
    held=[ts[i] for ts in series for i in (1,2)]
    first=series[0]
    out=dict(valid=1,ratio0=first[0][15],alarm=int(first[0][15]>1.2),ratio=mean(t[15] for t in first[1:]))
    for name,k,suffix in (("label",11,""),("strict",RANK,"strict_")):
        lo=min(x[k-1] for x in held)
        hi=max(x[-k] for x in held)
        out.update({name:label(lo,hi),suffix+"lo":lo,suffix+"hi":hi,
                    suffix+"clear":int(hi<1.2),suffix+"close":int(1/1.05<lo and hi<1.05)})
    return out


def classify(q):
    a,b,c=sorted(q,key=lambda t:t["run"])
    assert [a["run"],b["run"],c["run"]]==[0,1,2]
    header={k:a[k] for k in CONFIG}
    group=a,b,c
    def test(arm,refs,valid=True):
        return compare(group,arm,refs,valid)
    both=("old","aa")
    if a["phase"]=="grid":
        good=all(all(t["checks"].values()) for t in group)
        new,library=test("new",both,good),test("new",("torch",),good)
        result=dict(**header,**new,**{"torch_"+k:v for k,v in library.items()})
        assert library["valid"]==new["valid"]
        for k,prefix in (("label",""),("strict","strict_")):
            result[prefix+"opposite"]=int({new[k],library[k]}=={"gain","loss"})
            result[prefix+"miss"]=int(new[k]=="loss" and library[k]!="loss")
        yield "reference",result
        return
    original=test("new",both)
    if a["phase"]!="noninner":
        yield "axes",dict(**header,**original)
        return
    assert all(t["ctas"]==a["ctas"] and t["TILE_K"]==a["TILE_K"] for t in group)
    info=dict(**header,old_grid=a["ctas"]["old"],new_grid=a["ctas"]["new"],
              width=a["TILE_K"],block=a["TILE_N"])
    heuristic=test("heuristic",("new",))
    yield "axes",dict(**info,**original,**{"explicit_"+k:v for k,v in heuristic.items()})
    for arm in TILES:
        base=test(arm,both)
        direct=test(arm,("new",))
        row=dict(**info,arm=arm,grid=a["ctas"][arm],valid=int(all(x["valid"] for x in (original,base,direct))))
        for prefix,z in (("base_",base),("direct_",direct),("original_",original)):
            row.update({prefix+k:v for k,v in z.items()})
        for k,prefix in (("label",""),("strict","strict_")):
            valid=row["valid"]
            loss=valid and original[k]=="loss"
            retained=valid and original[k]=="gain"
            clear=bool(valid and base[prefix+"clear"])
            for f,flag in dict(loss=loss,gain=retained,recovered=loss and clear and direct[k]=="gain",
                           preserved=retained and base[k]=="gain",additional=valid and
                           original[prefix+"clear"] and base[k]=="loss").items():
                row[prefix+f]=int(flag)
        yield "tiles",row


def summary(table):
    for name,q in table.items():
        group=("pr","phase","prep")+(("arm",) if name=="tiles" else ())
        for key,rows in by(q,group).items():
            parts={"all":rows}
            if name=="reference":
                parts.update({pattern:v for (pattern,),v in by(rows,("pattern",)).items()})
            for scope,subset in sorted(parts.items()):
                record=dict(kind=name,**dict(zip(group,key)),scope=scope,n=len(subset),valid=sum(x["valid"] for x in subset))
                for k,prefix in (("label",""),("strict","strict_")):
                    counts={}
                    if name=="tiles":
                        for s in ("loss","gain","recovered","preserved","additional"):
                            counts[s]=sum(t[prefix+s] for t in subset)
                    else:
                        for tag in (("","torch_") if name=="reference" else ("",)):
                            for label in ("loss","gain"):
                                counts[tag+label]=sum(t[tag+k]==label for t in subset)
                        counts["hit"]=sum(t[k]=="loss" and t["alarm"] for t in subset)
                        if name=="reference":
                            for s in ("opposite","miss"):
                                counts[s]=sum(t[prefix+s] for t in subset)
                        elif key[1]=="noninner":
                            counts["close"]=sum(t.get("explicit_"+prefix+"close",0) for t in subset)
                    record.update({prefix+s:v for s,v in counts.items()})
                yield record


def main(root=RESULTS,dest=ROOT):
    files=sorted((root/"reductions").glob("*.jsonl.gz"))
    assert len(files)==12
    src=[x for p in files for x in cells(data(p))]
    table=dict(reference=[],axes=[],tiles=[])
    for q in by(src,CONFIG).values():
        for name,v in classify(q):
            table[name].append(v)
    assert [len(t) for t in table.values()]==[484,160,520]
    table["bounds"]=list(summary(table))
    for name,q in table.items():
        write_csv(dest/f"reduce_{name}.csv",q)
    print("reconstructed",len(src),"records, rank",RANK)


if __name__=="__main__":
    main()
