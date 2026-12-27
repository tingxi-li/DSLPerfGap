"""Rank existing alarms by process 0 only. Keep the gate and two independent labels."""
from math import comb, isclose, isfinite

from .build import HERE
from .charge_report import fresh
from .design import read
from .frontier import LEGACY, MARGINS, ROOT, evidence, subsets
from .graph_report import by
from .stats import write_csv

POLICIES=("ratio","delta","uniform")
CAPS=(1,2)
PHASE_FIELDS=("ratio","delta","old_us","lo","hi","delta_lo")


def menu(items,target):
    """Screen and order all flagged inputs. No access to the validation measurements."""
    assert target in MARGINS
    screened=[(int(t["index"]),float(t["ratio0"]),float(t["delta0"])) for t in items]
    assert len(screened)==len({k for k,_,_ in screened})
    assert all(isfinite(r) and r>0 and isfinite(d) for _,r,d in screened)
    flagged=[t for t in screened if t[1]>1.20 and (target=="relative" or t[2]>2)]
    return {h:[z[0] for z in sorted(flagged,key=lambda v:(-v[j],v[0]))]
            for j,h in enumerate(("ratio","delta"),1)}


def random_hit(total,available,budget):
    assert 0<=available<=total and 0<=budget
    size=min(total,budget)
    return 1-comb(total-available,size)/comb(total,size)


def compare(items,target):
    ordering=menu(items,target)
    alarms=set(ordering["ratio"])
    assert alarms==set(ordering["delta"])
    label="harmed" if target=="relative" else "harm2"
    confirmed={t["index"] for t in items if t[label]}
    possible=confirmed&alarms
    for budget in CAPS:
        size=min(budget,len(alarms))
        for policy in POLICIES:
            indices=None if policy=="uniform" else ordering[policy][:budget]
            located=(random_hit(len(alarms),len(possible),size) if indices is None
                     else int(any(j in confirmed for j in indices)))
            chance=int(bool(possible))
            loss=int(bool(confirmed))
            no_signal=loss-chance
            skipped=chance-located
            assert 0<=skipped<=1 and no_signal in (0,1)
            yield dict(target=target,budget=budget,policy=policy,n=len(items),alerts=len(alarms),
                       signaled=int(bool(alarms)),confirmed=len(confirmed),harm=loss,available=chance,
                       unverifiable=int(bool(alarms) and not possible),
                       false=int(bool(alarms) and not loss),attempted=size,extra=2*size,
                       located=located,miss=loss-located,no_signal=no_signal,skipped=skipped,
                       chosen=" ".join(map(str,indices)) if indices is not None else "")


def normalize(q,records):
    """Use paired effects directly, including independent absolute differences."""
    out=dict(index=int(q["index"]),name=q.get("name",""),alarm=int(q["alarm"]),
             harmed=int(q["harmed"]),harm2=int(q["harm2"]))
    if records is not None:
        assert sorted(v["run"] for v in records)==["0","1","2"]
        assert all(int(v["valid"]) for v in records)
        columns={k+t["run"]:t[k] for t in records for k in PHASE_FIELDS}
    else:
        columns=q
    for r in ("0","1","2"):
        for key in PHASE_FIELDS:
            col=key+r
            if col in columns and columns[col]!="":
                out[col]=float(columns[col])
                assert isfinite(out[col])
        for k in ("ratio","delta"):
            if k+r in q:
                assert out[k+r]==float(q[k+r])
        assert 0<out["lo"+r]<=out["hi"+r] and out["old_us"+r]>0
    assert out["alarm"]==(out["ratio0"]>1.20)
    assert out["harmed"]==(min(out["lo1"],out["lo2"])>1.20)
    assert not out["harm2"] or out["harmed"]
    if "delta_lo1" in out:
        assert out["harm2"]==(out["harmed"] and min(out["delta_lo1"],out["delta_lo2"])>2)
    return out


def build(dest,inventory,include="IJKLM"):
    accounts={q["url"]:q for q in read(HERE/"accounts.csv")}
    claims={q["url"]:q for k in ("claims","review_claims") for q in read(HERE/(k+".csv"))}
    assert len(accounts)==len(claims)==174
    current={f:by(fresh("runs",f,dest),("pr","index")) for f in include}
    overview={(t["frame"],t["url"]):t for t in inventory}
    details=[]
    decisions=[]
    cards=[]
    for record,op,series,gain,queries,_ in evidence(dest,include):
        f,url=record["frame"],record["url"]
        i=overview.pop((f,url))
        assert i["op"]==op
        metadata={k:i[k] for k in ("frame","url","repository","identifier","pr","selected","op","mode")}
        acct=accounts[url]
        specific=claims[url]
        card=dict(**metadata,series=series,review_basis=i["tier"],source_evidence=specific["basis"],
                  account=acct["account"],api_merged=acct["api_merged"],landed=specific.get("new",acct["api_commit"]),
                  eligible=i["eligible"],admitted=i["admitted"],repeated=i["repeated"],speed0=gain,
                  state=i["state"],n=i["n"],harm=i["harm"],plus2=i.get("plus2"),
                  losses=i["losses"],alarms=i.get("alarms"))
        assert len(card["landed"])==40 and int(card["admitted"])==record["admitted"]
        if not record["admitted"]:
            cards.append(card)
            continue
        cells=[]
        for q in queries:
            source=None if f in LEGACY else current[f][record["pr"],q["index"]]
            cells.append(normalize(q,source))
        assert len(cells)==int(i["n"])>0
        assert sum(t["harmed"] for t in cells)==int(i["losses"])
        assert sum(t["harm2"] for t in cells)==int(i["plus2_n"])
        assert sum(t["alarm"] for t in cells)==int(i["alarms"])
        for endpoint in MARGINS:
            order=menu(cells,endpoint)
            for seq,keys in order.items():
                for rank,j in enumerate(keys,1):
                    c,=[t for t in cells if t["index"]==j]
                    c[endpoint+"_"+seq+"_rank"]=rank
            decisions.extend(dict(**metadata,**x) for x in compare(cells,endpoint))
        details.extend(dict(**metadata,**t) for t in cells)
        pick=menu(cells,"relative")["ratio"]
        if pick:
            sample,=[t for t in cells if t["index"]==pick[0]]
            card.update({"alert_"+k:v for k,v in sample.items() if not k.endswith("_rank")})
        cards.append(card)
    assert not overview
    return cards,details,decisions


MEASURES=("n","alerts","signaled","confirmed","harm","available","unverifiable","false","attempted","extra",
          "located","miss","no_signal","skipped")


def groups(cards,decisions,include="IJKLM"):
    selected=[dict(c,selected=int(c["selected"]),admitted=int(c["admitted"]),repeated=int(c["repeated"])) for c in cards]
    parts=by(decisions,("target","budget","policy"))
    assert len(parts)==len(MARGINS)*len(CAPS)*len(POLICIES)
    for tag,v in subsets(selected,include):
        if not v:
            continue
        ids={(t["frame"],t["url"]) for t in v if t["admitted"]}
        assert len(ids)==sum(t["admitted"] for t in v)
        for (target,cap,policy),items in sorted(parts.items()):
            data=[t for t in items if (t["frame"],t["url"]) in ids]
            assert len(data)==len(ids)
            measures={key:sum(t[key] for t in data) for key in MEASURES}
            assert isclose(measures["harm"],measures["located"]+measures["no_signal"]+measures["skipped"])
            yield dict(subset=tag,target=target,budget=cap,policy=policy,admitted=len(ids),**measures)


def main(dest=ROOT):
    inventory=read(dest/"frontier_inventory.csv")
    cards,details,decisions=build(dest,inventory)
    summary=list(groups(cards,decisions))
    clean=[t for t in cards if int(t["selected"])]
    assert len(clean)==len({t["url"] for t in clean})==174
    check={z["subset"]:z for z in read(dest/"frontier_counts.csv")}
    for z in summary:
        reference=check[z["subset"]]
        target="harm" if z["target"]=="relative" else "plus2"
        for key,source in (("admitted","admitted"),("harm",target),("n","queries")):
            assert z[key]==int(reference[source])
    for name,entries in dict(cards=clean,inputs=details,decisions=decisions,summary=summary).items():
        write_csv(dest/f"confirmation_{name}.csv",entries)
    print(len(clean),"unique PRs",len(details),"inputs including any duplicated review")
    for v in summary:
        if v["subset"]=="inventory" and v["budget"]==1:
            print(v["target"],v["policy"],v["harm"],v["available"],round(v["located"],2))


if __name__=="__main__":
    main()
