"""Attribution of full model numeric exclusions to each side. See FIDELITY.md."""
from collections import Counter

from .build import RESULTS
from .design import read
from .graph_report import N,ROOT,STUDIES,by,describe_cell,extract_checks,max_of,sum_of
from .model_sensitivity import LABELS,PRIMARY
from .stats import data,write_csv


def failure(old,aa,test):
    if old and aa:
        return "ok" if test else "candidate"
    return "baseline" if test else "both"


def join(study,row,arm):
    def key(x):
        return "" if x is None else str(x)
    return tuple([study]+[key(row.get(k)) for k in STUDIES[study]]+[arm])


def agreement(study,arm,c):
    if study=="lookup":
        pair=ref=c
    else:
        pair=c["pair"]
        ref=c.get("reference",c.get("stock"))
    assert ref is not None
    info=extract_checks(study,c)
    num=info["predictions"]
    if study in ("kv_history","attention_scope"):
        num=1
    native=(int(c["top1"]) if c.get("top1") is not None else ref.get("same_top1"))
    same=pair.get("same_top1")
    for x in (native,same):
        assert x is None or (num and 0<=x<=num)
    return dict(valid=int(info["valid"]),strict=int(pair["strict"]),exact=int(pair["exact"]),
                pair_l2=pair["rel_l2"],ref_l2=ref["rel_l2"],ref_exact=int(ref["exact"]),
                ref_strict=int(ref["strict"]),parent=c.get("parent_exact"),
                ref_max_abs=ref["max_abs"],pair_max_abs=pair["max_abs"],
                top_total=num if same is not None else None,top_changed=num-same if same is not None else None,
                ref_total=num if native is not None else None,
                ref_changed=num-native if native is not None else None,
                same_logits=c.get("same_logits"),agreement=c.get("anchor_ok"))


def audit_setting(study,keys,checks):
    by_request=by(checks,("run","request"))
    assert set(by_request)=={(r,j) for r in (0,1,2) for j in range(N)}
    arms=None
    for (r,j),items in by_request.items():
        block={x["arm"]:agreement(study,x["arm"],x) for x in items}
        assert len(block)==len(items)
        if arms is None:
            arms=block.keys()
        else:
            assert arms==block.keys()
        info=dict(study=study,**dict(zip(STUDIES[study],keys)),run=r,request=j)
        old=block["old"]
        duplicate=block["aa"]
        for arm,rec in block.items():
            if arm in ("old","aa","eager"):
                continue
            tag=failure(old["valid"],duplicate["valid"],rec["valid"])
            row=dict(**info,arm=arm,primary=int(arm==PRIMARY[study]),failure=tag,
                     old=old["valid"],aa=duplicate["valid"],candidate=rec["valid"],
                     aa_exact=duplicate["exact"],old_l2=old["ref_l2"],aa_l2=duplicate["ref_l2"],
                     old_to_ref=old["ref_changed"],old_anchor=old["agreement"],**rec)
            if study=="lookup":
                # Both comparisons here were made against the same stock logits.
                row["exact"]=int(old["exact"] and rec["exact"])
                row["strict"]=row["exact"]
            yield row


def capture(study,files):
    checks=[]
    for path in files:
        raw=data(path)
        assert not any(q.get("smoke") for q in raw)
        checks.extend(c for c in raw if c["kind"]=="check" and c["phase"]=="full")
    for key,group in by(checks,STUDIES[study]).items():
        yield from audit_setting(study,key,group)


def summarize(study,items,base):
    assert len(items)==N*3
    screen=[x for x in items if x["run"]==0]
    held=[x for x in items if x["run"]!=0]
    assert len(screen)==N
    def ok(rows,*arms):
        return int(all(v[k] for v in rows for k in arms))
    assert int(base["screen_valid"])==ok(screen,"old","candidate")
    assert int(base["valid"])==ok(held,"old","candidate")
    assert int(base["aa_valid"])==ok(held,"old","aa")
    assert int(base["valid_all"])==ok(items,"old","aa","candidate")
    out=dict(study=study,**describe_cell(study,items[0]),arm=items[0]["arm"],
             primary=int(base["primary"]),decision=base["both_material"],stable_aa=int(base["stable_aa"]))
    assert out["primary"]==items[0]["primary"] and out["decision"] in LABELS
    for sub,tag in ((screen,"screen"),(held,"held"),(items,"all")):
        old,aa,test=(ok(sub,col) for col in ("old","aa","candidate"))
        out.update({tag:failure(old,aa,test),tag+"_exact":ok(sub,"exact"),
                    tag+"_strict":ok(sub,"strict"),tag+"_aa_exact":ok(sub,"aa_exact"),
                    tag+"_old_fail":sum(not x["old"] for x in sub),
                    tag+"_aa_fail":sum(not x["aa"] for x in sub),
                    tag+"_candidate_fail":sum(not x["candidate"] for x in sub)})
        for k in ("top_total","top_changed","ref_total","ref_changed","old_to_ref"):
            out[tag+"_"+k]=sum_of(q[k] for q in sub)
        for k in ("pair_l2","old_l2","aa_l2","ref_l2","ref_max_abs","pair_max_abs"):
            out[tag+"_"+k]=max_of(q[k] for q in sub)
        for k in ("agreement","old_anchor","same_logits","parent"):
            vals=[v[k] for v in sub]
            out[tag+"_"+k]=None if None in vals else int(all(vals))
    assert (out["decision"]=="invalid")==bool(out["held"]!="ok")
    if out["decision"]=="unstable":
        assert not out["stable_aa"]
    return out


def counts(items):
    for (study,pr),group in by([x for x in items if x["primary"]],("study","pr")).items():
        for fold in ("screen","held","all"):
            c=Counter(x[fold] for x in group)
            ok=[x for x in group if x[fold]=="ok"]
            r=dict(study=study,pr=pr,phase=fold,settings=len(group),
                   **{k:c[k] for k in ("ok","baseline","candidate","both")},
                   decision_unstable=sum(x["decision"]=="unstable" for x in group))
            assert sum(c.values())==len(group)
            for k in ("exact","strict","aa_exact","agreement","old_anchor","same_logits"):
                r[k]=sum_of(x[fold+"_"+k] for x in group)
            for k in ("top_total","top_changed","ref_total","ref_changed","old_to_ref"):
                r[k]=sum_of(x[fold+"_"+k] for x in group)
            for k in ("exact","strict"):
                good=[x for x in ok if x[fold+"_"+k]]
                r["good_"+k]=len(good)
                for direction in ("slower","faster","inside","unresolved"):
                    r[direction+"_"+k]=sum(q["decision"]==direction for q in good)
            yield r


def screens(items):
    """Apply nested output checks without converting missing fields into successes."""
    def choices(x):
        yield "held",x["held"]=="ok"
        ok=x["all"]=="ok"
        yield "all",ok
        yield "strict",bool(ok and x["all_strict"])
        yield "exact",bool(ok and x["all_exact"])
        changes=x["all_top_changed"]
        yield "argmax_old",None if changes is None else (ok and changes==0)
        a,b=x["all_old_to_ref"],x["all_ref_changed"]
        yield "argmax_reference",None if None in (a,b) else (ok and a==b==0)

    for (study,pr),seq in by([r for r in items if r["primary"]],("study","pr")).items():
        checked=[dict(choices(x)) for x in seq]
        for test in checked[0]:
            missing=sum(x[test] is None for x in checked)
            keep=[r for r,z in zip(seq,checked,strict=True) if z[test]]
            out=Counter(x["decision"] for x in keep)
            assert out["invalid"]==0
            yield dict(study=study,pr=pr,gate=test,settings=len(seq),missing=missing,passed=len(keep),
                       failed=len(seq)-missing-len(keep),**{k:out[k] for k in LABELS if k!="invalid"})


def report(root=RESULTS,dest=ROOT):
    per=[]
    failures=[]
    baseline=read(dest/"model_baselines.csv")
    joiner={join(x["study"],x,x["arm"]):x for x in baseline}
    assert len(joiner)==len(baseline)
    for study in PRIMARY:
        files=sorted(p for p in (root/study).glob("*.jsonl.gz") if not p.name.startswith("mixed-"))
        data=list(capture(study,files))
        failures.extend(c for c in data if c["failure"]!="ok")
        for key,subset in by(data,STUDIES[study]+("arm",)).items():
            lookup=join(study,subset[0],key[-1])
            per.append(summarize(study,subset,joiner.pop(lookup)))
    assert not joiner
    print("full-model checks",len(per)*3*N,"failed contrasts",len(failures))
    write_csv(dest/"fidelity.csv",per)
    write_csv(dest/"fidelity_counts.csv",list(counts(per)))
    write_csv(dest/"fidelity_failures.csv",failures)
    write_csv(dest/"fidelity_gates.csv",list(screens(per)))


if __name__=="__main__":
    report()
