"""Two separate transfer panels. Retain the checked classifications and intervals."""
from collections import defaultdict
import csv

from book import TABLES

EXTRA_NAMES = dict(swint="Swin‑T", swins="Swin‑S", swin2t="SwinV2‑T", maxvit="MaxViT‑T",
                   p70="Pythia‑70M", Cora="GAT · Cora", BERT="BERT-SQuAD-8",
                   T5="T5 解码器", SSD="SSD-MobileNet-v1-12",
                   **{"YOLO-11":"Tiny YOLOv3 · 11","YOLO-12":"YOLOv3 · 12"})
EXTRA_CHANGES = {
    "zoo_replay":"Tile", "flat":"LayerNorm", "guard":"GroupNorm", "gat":"CSR 指针",
    "score_path":"Softmax", "score_fp":"Softmax", 3465:"分块预填充", 3510:"分页解码",
}
EXTRA_SCOPE = dict(prefill="预填充", decode="解码", chunk="分块预填充")
FRAMES = dict(cohort="A",history="B",dispatch="C",native="E")
FLAGS = "diluted diluted_all accumulated reversed local_to_all local_to_one".split()
PHASES = ("local","one","full")
NUMERIC = [p+"_"+k for p in PHASES for k in ("ratio","lo","hi","delta")] + ["extra_lo","extra_hi"]


def read_csv(folder, name):
    with (folder/(name+".csv")).open(encoding="utf-8",newline="") as f:
        yield from csv.DictReader(f)


def later_name(t):
    s=t["study"]
    g=t["geometry"]
    b=t["batch"]
    dt={"float":"FP32"}.get(t["dtype"],t["dtype"].upper())
    if s=="zoo_replay":
        subject="解码器长度 " if t["scope"]=="decoder" else "长度 " if t["key"]=="3" else "边长 "
        return f'{subject}{g} · 批 {b} · Tile {dt}'
    if s=="guard":
        return g.replace("x"," × ")+f' · 批 {b} · {dt}'
    if s=="flat":
        layout={"native":"原生存储","packed":"紧排权重"}[t["placement"]]
        return f'{layout} · 边长 {g} · 批 {b} · {dt}'
    if s=="gat":
        return ("单图" if b=="1" else f'{b} 份图副本')+" · CSR · FP32"
    assert s in ("score_path","score_fp","backend")
    n,q=g.split("/")
    placement="显式路径" if s.startswith("score") else "分页"
    return f'{EXTRA_SCOPE[t["scope"]]} · 总长 {n} · 查询 {q} · {dt} · {placement}'


def common(row, floor, early):
    pr=row["pr"]
    gate=("below" if row["admitted"]=="0" else
          "harm" if (row["outside_harm"]=="True" if early else row["held"]=="1") else "pass")
    assert row["url"].startswith("https://github.com/") and row["url"].endswith("/pull/"+pr)
    ok=row["status"]=="eligible"
    out=dict(url=row["url"],pr=pr,gate=gate,study=row["study"],status=row["status"],
             frame=FRAMES[row["frame"]] if early else row["frame"],
             model=row["model"],sites=int(row["n" if early else "sites"]),
             active=int(row["active"])*(1 if early else int(row["sites"])),
             ref_local_us=row["local_old_us" if early else "local_left_us"],
             ref_model_us=row["model_old_us" if early else "full_left_us"],
             extra_pp=row["extra_pp" if early else "extra_ratio"],
             extra_us=row["extra_us" if early else "extra_delta"],
             min_us=row["local_floor" if early else "min_us"],**{k:row[k] for k in NUMERIC})
    assert (out["active"]==0)==(out["status"]=="bypass")
    for phase in PHASES:
        out[phase]=row[phase] if ok else ""
    out["local2"]=floor["local2" if early else "local"] if ok else ""
    for k in FLAGS:
        out[k]=row[k] if ok else ""
        out["floor_"+k]=floor[("floor_" if early else "")+k] if ok else ""
        if ok:
            assert out[k] in ("0","1") and out["floor_"+k] in ("0","1")
    return out


def collect_grid(first,names,folder=TABLES,late_folder=None,audit=True):
    out=[]
    def ident(study,pr,model,coord):
        return "/".join([study,str(pr),model,*coord])
    index={ident(v["study"],v["pr"],v["model"],v["coordinates"].values()):v for v in first}
    for t in read_csv(folder,"transfer_settings"):
        keys=next(v["coordinates"] for v in first if v["study"]==t["study"])
        link=ident(t["study"],t["pr"],t["model"],[t[k] for k in keys])
        v=index.pop(link)
        rec=common(t,t,True)
        assert rec["url"]==v["url"] and rec["status"]==v["matched"]["status"]
        rec.update(series="first",case=link,op=v["label"],title=v["title"],input=v["input"],
                   source=t["model_source"],site=int(t["site"])+1,timer="events",local_inputs=6,requests=6,
                   duplicate=t["local_duplicate"],scope=t["study"])
        out.append(rec)
    assert not index
    groups=defaultdict(dict)
    for t in read_csv(late_folder or folder,"later_transfer_cases"):
        assert t["rule"] not in groups[t["case"]]
        groups[t["case"]][t["rule"]]=t
    titles={**names,**EXTRA_NAMES}
    for rules in groups.values():
        assert set(rules)=={"primary","floor","margin2"}
        r=rules["primary"]
        b=rules["floor"]
        assert all(b[k]==r[k] for k in NUMERIC+["status","one","full","frame","study","active"])
        rec=common(r,b,False)
        label=EXTRA_CHANGES[int(r["pr"]) if r["study"]=="backend" else r["study"]]
        rec.update(series="later",case=r["case"],op=label,title=titles.get(r["model"],r["model"]),
                   input=later_name(r),source="git",site=1,timer=r["timer"],
                   local_inputs=int(r["local_inputs"]),requests=int(r["requests"]),duplicate="1",scope=r["scope"])
        out.append(rec)
    assert len({x["case"] for x in out})==len(out)
    assert len({tuple(x[k] for k in ("op","title","pr","input")) for x in out})==len(out)
    assert all(list(x)==list(out[0]) for x in out)
    if audit:
        for name,n,prs in (("first",281,13),("later",314,8)):
            z=[v for v in out if v["series"]==name]
            assert len(z)==n and len({v["url"] for v in z})==prs
        assert len({v["url"] for v in out})==21
    return out
