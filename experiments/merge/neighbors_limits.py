"""Conservative outer sets for rare unit reversals on the finite public frame."""
from .neighbors_design import read
from .graph_report import ROOT, by
from .stats import write_csv

MENUS=("all","unit","increment","decrement","unit_shape","unit_arity","unit_outside",
       "small","half","boundary")
TESTS=("loss","reverse","extra")


def classify(a,b):
    """Return established, primary and not excluded. Failure cannot exclude an event."""
    published=int(a["printed_fast"])
    def unknown(t):
        return not int(t["stable"])
    possible_gain=unknown(a) or float(a["low"])<10/11
    possible_loss=unknown(b) or float(b["high"])>1.20
    possible_extra=unknown(b) or float(b["dhigh"])>2.0
    yes=int(a["joint_gain"])*published
    usual=int(a["gain"])*published
    could=int(possible_gain)*published
    return dict(loss=(int(b["joint_loss"]),int(b["loss"]),int(possible_loss)),
                reverse=(yes*int(b["joint_loss"]),usual*int(b["loss"]),could*int(possible_loss)),
                extra=(yes*int(b["joint_plus2"]),usual*int(b["plus2"]),could*int(possible_loss and possible_extra)))


def menus(q):
    yield "all"
    if int(q["unit"]):
        yield "unit"
        yield "increment" if int(q["after"])>int(q["before"]) else "decrement"
        yield "unit_"+q["kind"]
        if q["overlap"]=="new":
            yield "unit_outside"
    for k in ("half","small","boundary"):
        if int(q[k]):
            yield k


def estimates(edges,cells):
    for q in edges:
        if not int(q["primary"]):
            continue
        p=int(q["pr"])
        i=int(q["origin"])
        j=int(q["target"])
        a,b=cells[p,i],cells[p,j]
        status=classify(a,b)
        assert all(low<=usual<=hi for low,usual,hi in status.values())
        assert status["reverse"][:2]==(int(q["joint_reversal"]),int(q["reversal"]))
        assert status["extra"][:2]==(int(q["joint_reversal2"]),int(q["reversal2"]))
        for name in menus(q):
            row=dict(sample="framework" if q["frame"]=="FW" else "later",pr=p,edits=name,
                     origin=i,target=j,published=int(a["printed_fast"]),gain=int(a["gain"]),
                     stable=int(a["stable"])*int(b["stable"]))
            for test,(low,usual,hi) in status.items():
                row.update({test+"_established":low,test+"_usual":usual,test+"_outer":hi})
            yield row


def aggregate(rows):
    merged=[]
    for args,items in by(rows,("sample","pr","edits")).items():
        sample,p,name=args
        assert name in MENUS
        t=dict(sample=sample,pr=p,edits=name,links=len(items),destinations=len({x["target"] for x in items}),
               stable=sum(a["stable"] for a in items),printed=sum(a["published"] for a in items),
               eligible=sum(a["published"]*a["gain"] for a in items))
        for test in TESTS:
            for suffix in ("established","usual","outer"):
                k=test+"_"+suffix
                t[k]=sum(q[k] for q in items)
                t[k+"_destinations"]=len({q["target"] for q in items if q[k]})
        merged.append(t)
    for sample in ("later","framework"):
        for menu in MENUS:
            group=[r for r in merged if r["sample"]==sample and r["edits"]==menu]
            assert len(group)==len({v["pr"] for v in group})
            total=dict(sample=sample,pr="panel",edits=menu,changes=len(group))
            for k in ("links","destinations","stable","printed","eligible"):
                total[k]=sum(v[k] for v in group)
                total[k+"_prs"]=sum(bool(v[k]) for v in group)
            for test in TESTS:
                for suffix in ("established","usual","outer"):
                    k=test+"_"+suffix
                    total[k]=sum(v[k] for v in group)
                    total[k+"_destinations"]=sum(v[k+"_destinations"] for v in group)
                    total[k+"_prs"]=sum(bool(v[k]) for v in group)
            merged.append(total)
    return merged


def main(dest=ROOT):
    cells={(int(q["pr"]),int(q["index"])):q for q in read(dest/"neighbors_inputs.csv") if int(q["primary"])}
    links=read(dest/"neighbors_links.csv")
    data=list(estimates(links,cells))
    assert len([q for q in data if q["edits"]=="all"])==2422
    summary=aggregate(data)
    write_csv(dest/"neighbors_bounds.csv",summary)
    for x in summary:
        if x["pr"]=="panel" and x["edits"] in ("unit","all"):
            print(x["sample"],x["edits"],x["reverse_established_prs"],x["reverse_usual_prs"],x["reverse_outer_prs"])


if __name__=="__main__":
    main()
