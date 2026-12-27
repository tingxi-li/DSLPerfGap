"""Performance of the same full replacement at neighboring workload levels."""
from collections import Counter
from itertools import combinations

from .design import read
from .fidelity import join
from .graph_report import ROOT, STUDIES, by
from .model_sensitivity import label
from .stats import write_csv
from .transfer_views import views

AXES=("batch","replicas","size","width","tokens","length","total","query","prefill","p")
BOTH=("faster","slower")
RULES=(("primary",.01),("double",.02),("full_only",.01))


def common(t,key,panel,screen,stable,detail):
    status=t["status"]
    valid=t["full_valid"]=="1"
    forward="bypass" if status=="bypass" else "invalid" if not valid else "unstable" if not stable else "eligible"
    assert status!="eligible" or forward=="eligible"
    row=dict(panel=panel,key=key,pr=t["pr"],url=t["url"],model=t["model"],study=t["study"],
             admitted=t["admitted"],status=status,forward=forward,screen=float(screen),detail=detail,
             ratio=float(t["full_ratio"]),lo=float(t["full_lo"]),hi=float(t["full_hi"]),delta=float(t["full_delta"]))
    assert row["screen"]>0
    for rule,margin in RULES:
        state=row["forward" if rule=="full_only" else "status"]
        row[rule]=label(row["lo"],row["hi"],margin) if state=="eligible" else state
    if status=="eligible":
        assert t["full"]==row["primary"],(key,t["full"],row["primary"])
    return row


def early(folder=ROOT):
    records=dict(views(read(folder/"transfer_settings.csv")))["distinct"]
    sources=read(folder/"model_baselines.csv")
    lookup={join(v["study"],v,v["arm"]):v for v in sources if v["primary"]=="1"}
    assert len(lookup)==len(records)+54==281
    for t in records:
        s=t["study"]
        k=join(s,t,t["full_arm"])
        ref=lookup[k]
        args={i:t[i] for i in STUDIES[s] if i not in ("pr","model") and t[i]}
        assert ref["valid_all"]==t["full_valid"] and ref["ratio"]==t["full_ratio"]
        z=common(t,"/".join(k),"first",ref["ratio0"],int(ref["stable_aa"]),format_args(args))
        # A single request axis, excluding LM changes in the input source.
        if s=="kv_history":
            args=dict(query=args["chunk"],total=args["length"])
        yield z,dict(family=s,**args)


def geometry(t):
    s=t["study"]
    family="score" if s in ("score_path","score_fp") else s
    params=dict(family=family,dtype=t["dtype"],placement=t["placement"],timer=t["timer"])
    if family in ("score","backend"):
        n,q=t["geometry"].split("/")
        params.update(query=q,total=n)
    else:
        params.update(scope=t["scope"])
        if s=="gat":
            params.update(replicas=t["batch"])
        else:
            params.update(batch=t["batch"])
            if s=="guard":
                h,w=t["geometry"].split("x")
                if t["placement"]=="square":
                    assert h==w
                    params.update(size=w)
                else:
                    params.update(height=h,width=w)
            elif s=="zoo_replay":
                a="length" if t["model"] in ("BERT","T5") else "size"
                params[a]=t["size"]
            else:
                assert s=="flat"
                params.update(size=t["geometry"])
    return params


def late(folder=ROOT):
    rows=[t for t in read(folder/"later_transfer_cases.csv") if t["rule"]=="primary"]
    screen={v["case"]:v["ratio"] for v in read(folder/"later_transfer_runs.csv")
            if v["base"]=="old" and v["effect"]=="full" and v["run"]=="0"}
    assert len(screen)==len(rows)==314
    for v in rows:
        params=geometry(v)
        yield common(v,v["case"],"later",screen[v["case"]],int(v["model_stable"]),format_args(params)),params


def format_args(args):
    return " ".join(str(k)+"="+str(v) for k,v in sorted(args.items()))


def lines(args):
    """N and Q may grow together in complete prefill. Other axes must be held fixed."""
    for axis in AXES:
        if axis in args:
            others={k:v for k,v in args.items() if k!=axis}
            yield axis,float(args[axis]),format_args(others)
    if "query" in args and args["query"]==args["total"]:
        other={k:v for k,v in args.items() if k not in ("query","total")}
        yield "prefill",float(args["total"]),format_args(dict(other,path="prefill"))


def pair_info(u,v,rule):
    left,right=u[rule],v[rule]
    ok=all(t not in ("invalid","unstable","bypass") for t in (left,right))
    assert not ok or all(t in (*BOTH,"inside","unresolved") for t in (left,right))
    gain_loss={left,right}==set(BOTH)
    lead=[(a,b) for a,b in ((u,v),(v,u)) if a["screen"]<=1/1.10]
    # An alarm here is a confirmed material model loss at the opposite end.
    crossing=any(b[rule]=="slower" for a,b in lead)
    strict=any(a[rule]=="faster" and b[rule]=="slower" for a,b in lead)
    decisive=ok and "unresolved" not in (left,right)
    return dict(left=left,right=right,eligible=int(ok),resolved=int(decisive),
                gain_loss=int(gain_loss),gain_inside=int({left,right}=={"inside","faster"}),
                loss_inside=int({left,right}=={"inside","slower"}),has_screen=int(ok and bool(lead)),
                screen_loss=int(ok and crossing),confirmed_screen_loss=int(ok and strict))


def mixed_experiment(axis,u,v):
    """Identify the four planned validation pairs using their complete workload keys."""
    params=[dict(t.split("=",1) for t in q["detail"].split()) for q in (u,v)]
    study=u["study"]
    def setting(key,values):
        return {float(row[key]) for row in params}==set(values)
    point=axis,u["pr"],u["model"]
    if point==("batch","1112","resnet") and setting("size",[224]) and setting("batch",[1,16]):
        return "U"
    if point==("query","16828","tiny") and study=="kv_history" and setting("length",[2048]) and setting("chunk",[1,2]):
        return "U"
    if point==("p","2752","qwen") and setting("batch",[16]) and setting("p",[.8,1.]):
        return "U"
    if point==("total","3510","q3") and setting("query",[1]) and setting("total",[65,4096]):
        return "U2"
    return ""


def index(values):
    nodes={}
    menu={}
    for row,args in values:
        key=row["key"]
        assert key not in nodes
        nodes[key]=row
        for axis,num,other in lines(args):
            line=(row["panel"],row["url"],row["model"],axis,other)
            series=menu.setdefault(line,{})
            assert num not in series,(line,num)
            series[num]=key
    used=set()
    degree=Counter()
    edges=[]
    for group,d in sorted(menu.items()):
        panel,url,model,axis,held=group
        order=sorted(d)
        for i,j in combinations(range(len(order)),2):
            a,b=order[i],order[j]
            u,v=nodes[d[a]],nodes[d[b]]
            assert u["pr"]==v["pr"] and u["admitted"]==v["admitted"]
            sid=frozenset((d[a],d[b]))
            assert sid not in used
            used.add(sid)
            degree.update(sid)
            row=dict(panel=panel,pr=u["pr"],url=url,model=model,axis=axis,fixed=held,
                     x=a,y=b,source=d[a],target=d[b],planned=len(order),adjacent=int(j==i+1),
                     unit=int(b-a==1),cross_collection=int(u["study"]!=v["study"]),admitted=u["admitted"],
                     screen0=u["screen"],screen1=v["screen"],ratio0=u["ratio"],ratio1=v["ratio"],
                     delta0=u["delta"],delta1=v["delta"],mixed=mixed_experiment(axis,u,v))
            for rule,_ in RULES:
                edges.append(dict(**row,rule=rule,**pair_info(u,v,rule)))
    return [dict(**v,degree=degree[k]) for k,v in sorted(nodes.items())],edges


def summary(edges):
    for (panel,rule),group in sorted(by(edges,("panel","rule")).items()):
        filters=[("panel","all",group)]
        for key in ("pr","model","axis","admitted","unit","cross_collection"):
            filters.extend((key,v,q) for (v,),q in sorted(by(group,(key,)).items()))
        for var,key,line in filters:
            for sample in ("neighbor","any"):
                z=[v for v in line if sample=="any" or v["adjacent"]]
                prs=lambda x:len({t["url"] for t in x})
                n=lambda x:len({t[k] for t in x for k in ("source","target")})
                out=dict(panel=panel,rule=rule,sample=sample,subset=var,level=key,pairs=len(z),prs=prs(z),nodes=n(z))
                for field in ("eligible","resolved","gain_loss","gain_inside","loss_inside","has_screen",
                              "screen_loss","confirmed_screen_loss"):
                    selected=[t for t in z if t[field]]
                    out[field]=len(selected)
                    out[field+"_prs"]=prs(selected)
                    out[field+"_nodes"]=n(selected)
                yield out


def main(folder=ROOT):
    nodes,edges=index([*early(folder),*late(folder)])
    assert len(nodes)==541 and len({t["url"] for t in nodes})==20
    primary=[v for v in edges if v["rule"]=="primary"]
    assert Counter(t["mixed"] for t in primary if t["mixed"])=={"U":3,"U2":1}
    total=list(summary(edges))
    for name,z in (("settings",nodes),("pairs",edges),("sensitivity",total)):
        write_csv(folder/f"model_{name}.csv",z)
        print(name,len(z))
    for t in total:
        if t["rule"]=="primary" and t["subset"]=="panel":
            print(t["panel"],t["sample"],t["eligible"],t["gain_loss"],t["gain_loss_prs"])


if __name__=="__main__":
    main()
