"""Project overlap between the 32 completed pilot cases and the later inference study."""
from urllib.parse import urlsplit
from .design import read
from .graph_report import ROOT
from .stats import write_csv


def identity(url):
    p=urlsplit(url)
    assert (p.scheme,p.netloc,p.query,p.fragment)==("https","github.com","","")
    owner,repo,part,n=p.path.strip("/").casefold().split("/")
    assert owner and repo and part=="pull" and int(n)>0
    return owner,repo,int(n)


def annotate(primary,pilot):
    source={identity(x["url"]) for x in pilot if x["complete_pilot"]=="1"}
    assert len(source)==32==sum(int(x["complete_pilot"]) for x in pilot)
    projects={k[:2] for k in source}
    owners={k[0] for k in source}
    assert len(projects)==len(owners)==6
    examples={("linkedin","liger-kernel",1112),("vllm-project","vllm",16828)}
    assert examples<=source
    seen=set()
    for t in primary:
        k=identity(t["url"])
        assert k not in seen and k[:2]==tuple(t["repository"].casefold().split("/"))
        seen.add(k)
        assert int(t["pr"])==k[2]
        assert t["frame"] in tuple("ABCDEFIJKLM")
        yield dict(url=t["url"],frame=t["frame"],pr=t["pr"],repository=t["repository"],
                   account=t["account"],example=int(k in examples),pilot=int(k in source),
                   pilot_repo=int(k[:2] in projects),pilot_owner=int(k[0] in owners),
                   extraction=int(t["frame"]=="A"),
                   **{key:int(t[key]=="1") for key in ("eligible","admitted","confirmed","joint","joint2","plus2")})


def subsets(entries):
    yield "all","",entries
    for key in ("example","pilot","pilot_repo","extraction"):
        yield "no_"+key,"",[t for t in entries if not t[key]]
    for topic in ("repo","owner"):
        group=[t for t in entries if not t["extraction"] and not t["pilot_"+topic]]
        name="git_new_"+topic
        yield name,"",group
        for drop in sorted({t["repository"] for t in group}):
            yield name,drop,[t for t in group if t["repository"]!=drop]


def answer(inputs,subset,drop,group):
    allowed={t["url"] for t in group if t["admitted"]}
    outcomes=[t for t in group if t["confirmed"]]
    cells=[t for t in inputs if t["url"] in allowed]
    marked={t["url"] for t in cells if t["confirmed"]=="1"}
    assert allowed=={t["url"] for t in cells} and marked=={t["url"] for t in outcomes}
    for key in ("plus2","joint","joint2"):
        assert {t["url"] for t in cells if t[key]=="1"}=={t["url"] for t in outcomes if t[key]}
    return dict(subset=subset,dropped=drop,attempted=len(group),
                **{k:sum(q[k] for q in group) for k in ("eligible","admitted","confirmed","plus2","joint","joint2")},
                held=len(cells),losses=sum(t["confirmed"]=="1" for t in cells),
                projects=len({q["repository"] for q in outcomes}),
                accounts=len({q["account"] for q in outcomes}),
                repositories="|".join(sorted({q["repository"] for q in outcomes})))


def main(dest=ROOT):
    rows=list(annotate(read(dest/"change_index.csv"),read(dest/"original_prs.csv")))
    assert len(rows)==174 and sum(t["pilot"] for t in rows)==17
    assert sum(t["example"] for t in rows)==2
    assert all(t["example"]<=t["pilot"]<=t["pilot_repo"]<=t["pilot_owner"] for t in rows)
    assert all(t["joint2"]<=t["joint"]<=t["confirmed"]<=t["admitted"]<=t["eligible"] for t in rows)
    held=[t for t in read(dest/"workload_index.csv") if t["in_denominator"]=="1"]
    assert len(held)==1533
    summary=[answer(held,*part) for part in subsets(rows)]
    assert len(summary)==len({(v["subset"],v["dropped"]) for v in summary})
    for key,values in (("pilot_overlap",rows),("pilot_exclusions",summary)):
        write_csv(dest/(key+".csv"),values)
        print(key,len(values))


if __name__=="__main__":
    main()
