"""Further check the same 21 production build stages, without remeasuring."""
from argparse import ArgumentParser
from pathlib import Path

from .build import CACHE,RESULTS
from .clean_code import modules,package,summarize,SIZES,RECORD
from .design import read
from .graph_report import ROOT,by
from .stats import write_csv

ADDED="extended_code.csv"
LIBS="extended_sizes.csv"
CONTROL_SIZES="radix_control_sizes.csv"
CONTROL_CODE="radix_control_code.csv"
FAMILIES={"ext","cccl","ggml-pinned","native","fi","air","append","host",
          "intervene","replicas","int4","binding","kv_git","routing"}


def supplemental(root):
    records=[x for x in read(root/"radix_builds.csv") if x["arm"] in ("parent","merge") and x["k"]=="32"]
    assert sorted((x["arm"],x["v"],x["o"]) for x in records)==[
        (a,v,"32") for a in ("merge","parent") for v in ("0","32")]
    paths={Path("cccl/extensions")/x["commit"]/"radix_32_32.so":x["digest"] for x in records}
    assert len(paths)==2 and all(x["binary"]=="radix_32_32" and x["onesweep"]=="1" for x in records)
    return paths


def controls(clean,root=RESULTS,measured=CACHE):
    """Two previously absent comparison libraries. Keep the original 251 intact."""
    assert not (root/CONTROL_CODE).exists() and not (root/CONTROL_SIZES).exists()
    parts,libs=[],[]
    for p,key in sorted(supplemental(root).items()):
        for arm,base in (("measured",measured),("rebuild",clean)):
            assert not (base/p).is_symlink()
            h,sections=package(base,p)
            assert sections and (arm!="measured" or h["binary"]==key)
            tag=dict(id="cccl",path=str(p),arm=arm)
            libs.append(dict(**tag,**h,sections=len(sections)))
            parts.extend(dict(**tag,**s) for s in sections)
    write_csv(root/CONTROL_SIZES,libs)
    write_csv(root/CONTROL_CODE,parts)


def collect(clean,root=RESULTS,measured=CACHE):
    # Later transport build has its own two clean manifests.
    paths={f.relative_to(clean) for f in clean.rglob("*.so") if f.relative_to(clean).parts[0]!="transport"}
    paths.difference_update(supplemental(root))
    assert modules(clean)==modules(measured) and modules(clean)<=paths
    assert {p.parts[0] for p in paths} | {"host"} ==FAMILIES
    paths.update(Path(f"cccl/unit/cases_{a}_{k}") for a in ("old","new") for k in (8,16))
    paths.update(Path(f"host/{kind}{i}") for kind in ("task","git") for i in (0,1))
    added=paths-modules(clean)
    assert len(paths)==251 and len(added)==165
    assert not (root/ADDED).exists() and not (root/LIBS).exists()
    parts,libs=[],[]
    for p in sorted(added):
        for a,d in (("measured",measured),("rebuild",clean)):
            assert not (d/p).is_symlink()
            tag=dict(id=p.parts[0],path=str(p),arm=a)
            empty=[]
            h,sections=package(d,p,empty)
            assert (not empty or str(p).startswith("cccl/unit/cases_"))
            libs.append(dict(**tag,**h,sections=len(sections),link52=len(empty)))
            parts.extend(dict(**tag,**section) for section in sections)
    write_csv(root/ADDED,parts)
    write_csv(root/LIBS,libs)


def all_components(root):
    added=read(root/LIBS)
    groups={x["id"] for x in added}
    assert groups==FAMILIES
    for r in added:
        assert r["id"]==r["path"].split("/")[0]
        assert int(r["link52"])==int(r["path"].startswith("cccl/unit/cases_"))
    earlier=list(summarize(read(root/SIZES),read(root/RECORD),{r["id"] for r in read(root/SIZES)}))
    result=[dict(row,id="A") for row in earlier]
    result.extend(summarize(added,read(root/ADDED),groups))
    assert len(set(x["path"] for x in result))==len(result)==251
    for r in result:
        r["shared_library"]=int(r["path"].endswith(".so"))
        r["device"]=int(r["gpu"]>0)
    assert sum(x["shared_library"] for x in result)==243
    return result


def overview(rows):
    counters=("shared_library","device","binary_equal","host_equal","gpu","rebuilt","shared",
              "same_names","ordered","bag","bytes","shared_bytes")
    groups=by(rows,("id",))
    for (name,),items in [*sorted(groups.items()),(("total",),rows)]:
        yield dict(group=name,products=len(items),**{k:sum(x[k] for x in items) for k in counters})


def report(root=RESULTS,dest=ROOT):
    rows=all_components(root)
    table=list(overview(rows))
    write_csv(dest/"rebuild_all.csv",rows)
    write_csv(dest/"rebuild_families.csv",table)
    libs=read(root/CONTROL_SIZES)
    assert {Path(x["path"]):x["binary"] for x in libs if x["arm"]=="measured"}==supplemental(root)
    extra=list(summarize(libs,read(root/CONTROL_CODE),{"cccl"}))
    assert len(extra)==2 and all(x["gpu"] for x in extra)
    assert not {x["path"] for x in extra}&{x["path"] for x in rows}
    write_csv(dest/"rebuild_radix_control.csv",extra)
    print(table[-1])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--clean",type=Path)
    p.add_argument("--controls-only", action="store_true")
    a=p.parse_args()
    if a.clean:
        if not a.controls_only:
            collect(a.clean)
        controls(a.clean)
    report()
