"""Build the standalone full-model evidence viewer from checked tables."""
from collections import defaultdict
from argparse import ArgumentParser
import csv
import gzip
import json
from pathlib import Path

from book import HERE,ROOT,EXP,TABLES
from effect_grid import collect_grid
from mix_view import load_mix
from warning_view import load_warnings
from prefix_view import load_prefix

OUT=ROOT/"work/model-impact.html"
FIELDS=dict(kv_history="pr model length chunk",attention_scope="pr model length chunk",
            lm_scope="pr model path batch tokens",sites="op pr model size batch",
            awq="op pr model size batch",air_model="pr model batch p",lookup="pr model length")
NAMES=dict(resnet="ResNet‑50 GN",bit="BiT ResNet‑v2",unet="DDPM U‑Net",
           qwen="Qwen2.5‑0.5B",tiny="TinyLlama‑1.1B",q25_3="Qwen2.5‑3B",q3="Qwen3‑0.6B",
           smol17="SmolLM2‑1.7B",pythia="Pythia‑410M",swin="Swin‑B",convnext="ConvNeXt‑B",
           awq05="Qwen2.5‑0.5B AWQ",awq15="Qwen2.5‑1.5B AWQ",awq30="Qwen2.5‑3B AWQ",awq40="Qwen3‑4B AWQ")
NICK={
    "kv_history":"分页注意力 · Git",
    "attention_scope":"分页注意力 · 提取版",
    "awq":"AWQ 反量化",
    "air_model":"Top‑P",
    1112:"GroupNorm",8935:"LayerNorm",20331:"INT8 激活量化",26234:"RMSNorm 方差",
    27931:"RMSNorm 向量化",29512:"SwiGLU",4733:"SiLU × up · 诊断",5614:"SiLU × up",
    1046:"Embedding · index_select",4579:"Embedding · index"}
ROLES=dict(first="首处",middle="中间",last="末处",quarter="前四分之一",half="前一半",
           even="偶数层",new="全部",all="全部",guard="宽度规则",specialized="尺寸特化",
           trim="删冗余尾部",hybrid="恢复旧 V",key="旧算法换 K",value="旧算法换 V",both="旧算法换 K 和 V")
OLD=("old_us","ratio","ratio1","ratio2","lo","hi","lower","upper","delta")
STATES=("main_half","main_material","main_double","both_half","both_material","both_double")


def csvrows(folder,stem):
    with (folder/(stem+".csv")).open(encoding="utf8",newline="") as fh:
        yield from csv.DictReader(fh)


def key(s,row):
    return tuple([s]+[str(row[k]) for k in FIELDS[s].split()])


def load_records(folder,study):
    return {k:[q for q in items if q["phase"]!="full" and q["arm"]=="new" and
               q["prep"]!="repeat" and (study!="lookup" or q["pattern"]=="real")]
            for k,items in groups(study,csvrows(folder,study+"_summary")).items()}


def groups(study,items):
    records=defaultdict(list)
    for q in items:
        s=study or q["study"]
        records[key(s,q)].append(q)
    return records


def trace_index(result_root):
    traces={}
    for study in FIELDS:
        if study in ("lookup","air_model"):
            continue
        for path in sorted((result_root/study).glob("*-0.jsonl.gz")):
            if path.name.startswith("mixed-"):
                continue
            with gzip.open(path,"rt") as fh:
                for line in fh:
                    r=json.loads(line)
                    if r["kind"]=="trace":
                        k=key(study,r)
                        assert k not in traces
                        traces[k]=r
    return traces


def workload(study,t):
    b=t.get("batch")
    if study=="sites":
        return f'批 {b} · '+("长度 "+t["size"] if t["model"]=="pythia" else f'{t["size"]} × {t["size"]}')
    if study=="lm_scope":
        return "解码 · 批 "+b if t["path"]=="decode" else "预填充 · "+t["tokens"]+" token"
    if study=="air_model":
        return f'批 {b} · p = {float(t["p"]):g}'
    if study=="awq":
        return ("默认分支" if t["op"]=="awq_default" else "强制反量化")+f' · {t["size"]} token'
    if study=="lookup":
        return f'{t["length"]} token'
    return f'总长 {t["length"]} · 查询 {t["chunk"]}'


def sortedkey(s,r):
    numbers=lambda k:float(r.get(k) or 0)
    return (int(r["pr"]),s,r["model"],r.get("op",""),r.get("path",""),
            *(numbers(k) for k in ("length","size","batch","tokens","p","chunk")))


def member(tr,role):
    if not tr:
        return 1
    plan=tr.get("plans",tr.get("plan"))
    active=plan[role]
    if isinstance(active,dict):
        return len(active)
    return sum(arm!="old" for arm in active)


STATS = ("screen","held","held_old_fail","held_aa_fail","held_candidate_fail",
         "held_exact","held_strict","held_pair_l2","held_old_l2","held_ref_l2",
         "held_top_changed","held_top_total","held_ref_changed","held_ref_total")


def fullrow(r,trace,fidelity):
    name=r["arm"]
    display=ROLES.get(name) or ("前 "+name[5:]+" 层" if name.startswith("first") else None)
    assert display,name
    assert fidelity['decision']==r['both_material'] and fidelity['arm']==name
    return dict(arm=name,label=display,n=member(trace,name),primary=int(r["primary"]),
                **{k:float(r[k]) for k in OLD},valid=int(r["valid"]),stable=int(r["stable_aa"]),
                alt1=float(r["alt1"]),alt2=float(r["alt2"]),**{k:r[k] for k in STATES},
                **{k:fidelity[k] for k in STATS},without_one=r["without_one"],every=r["every"])


def localrow(r,trace):
    q=r["phase"]
    multiplier=None
    if q=="op":
        display="独立算子"
    elif q=="update":
        display="写入与读取"
    elif q=="module":
        display="所在模块"
    else:
        display={"post":"归一化与筛选","lookup":"真实索引查表"}[q]
    if r["index"]:
        j=int(r["index"])
        sig=trace["signatures"][j]
        assert j==sig["index"]
        display+=" · "+" × ".join(map(str,sig["shape"]))
        if sig.get("groups"):
            display+=" · "+str(sig["groups"])+" 组"
        multiplier=sig["count"]
    if r["layer"]:
        display+=" · 第 "+str(int(r["layer"])+1)+" 层"
    return dict(name=display,stage=q,count=multiplier,**{k:float(r[k]) for k in
                ("ratio","ratio1","ratio2","lower","upper","old_us","new_us","delta")},
                valid=int(r["valid"]),exact=r["exact"])


def collect(folder=TABLES,audit=True):
    blocks=groups("",csvrows(folder,"model_baselines"))
    forecasts=groups("",csvrows(folder,"position_forecasts"))
    scores=groups("",csvrows(folder,"fidelity"))
    assert blocks.keys()==scores.keys()
    links=groups("",csvrows(folder,"transfer_settings"))
    assert links.keys()==blocks.keys()
    stocks=groups("sites",csvrows(folder if (folder/"stock_effects.csv").is_file() else TABLES,"stock_effects"))
    detail=trace_index(EXP/"results")
    refs={int(x["pr"]):x["url"] for x in csvrows(TABLES,"evidence") if int(x["pr"]) in NICK
          or int(x["pr"]) in (16828,63590,2752)}
    local={}
    for study in sorted({k[0] for k in blocks}):
        local.update(load_records(folder,study))
    results=[]
    for k,arms in sorted(blocks.items(),key=lambda x:sortedkey(x[0][0],x[1][0])):
        study=k[0]
        main,=[a for a in arms if a["primary"]=="1"]
        m=main["model"]
        pr=int(main["pr"])
        alias=NICK[study] if study in NICK else NICK[pr]
        tr=detail.get(k)
        assert (tr is None)==(study in ("lookup","air_model"))
        lookup={v["arm"]:v for v in scores[k]}
        assert len(lookup)==len(arms)
        positions=[]
        for rec in arms:
            if rec["arm"] in ("sdpa","stock"):
                continue
            positions.append(fullrow(rec,tr,lookup[rec["arm"]]))
        count=member(tr,main["arm"])
        points=sorted(positions,key=lambda r:(
            r["arm"] in ("trim","key","value","both","hybrid","guard","specialized"),
            r["n"],r["primary"],["first","first1","middle","last","half","even"].index(r["arm"])
            if r["arm"] in ("first","first1","middle","last","half","even") else 0))
        stages=[localrow(x,tr) for x in sorted(local[k],key=lambda v:(
                 v["phase"] in ("module","post","update"),int(v["index"] or -1),int(v["layer"] or -1)))]
        assert len(stages)>0
        forecast=[dict(scope=t["source"],estimate=float(t["forecast"]),err=float(t["absolute"]),
                       worst=float(t["worst"]),k=int(t["k"]),status=t["status"]) for t in forecasts[k]]
        assert bool(forecast)==(count>1)
        item=dict(study=study,pr=pr,url=refs[pr],label=alias,model=m,title=NAMES[m],
                  coordinates={name:main[name] for name in FIELDS[study].split() if name not in ("model","pr")},
                  input=workload(study,main),n=count,scale=float(main["old_us"]),
                  active=tr["dequant"] if study=="awq" else count,
                  aa1=float(main["aa1"]),aa2=float(main["aa2"]),
                  points=points,op=stages,forecast=forecast)
        matched,=links[k]
        assert matched["full_arm"]==main["arm"] and matched["full_ratio"]==main["ratio"]
        assert matched["url"]==refs[pr] and int(matched["active"])==item["active"]
        assert matched["single_arm"] in {p["arm"] for p in points}
        item["matched"]={t:matched[t] for t in (
            "frame development admitted outside_harm model_source site status local_duplicate "
            "local_ratio local_lo local_hi local_delta local_floor local local2 "
            "one_ratio one_delta one_lo one_hi one full_ratio full_delta full_lo full_hi full "
            "extra_pp extra_lo extra_hi extra_us diluted accumulated reversed local_to_all "
            "every_diluted every_accumulated every_reversed every_local_to_all"
        ).split()}
        item["stock"]=[{t:w[t] for t in ("arm","ratio","lower","upper","decision","old_us")}
                       for w in stocks.get(k,[]) if w["baseline"]=="stock"]
        assert len(item["stock"])==(4 if pr==1112 else 0)
        results.append(item)
    assert len({(r["study"],r["pr"],r["title"],r["input"]) for r in results})==len(blocks)
    if audit:
        assert len(blocks)==281 and len(detail)==245
        assert len(set(r["pr"] for r in results))==13
    return results


def build(folder=TABLES,out=OUT,partial=False,late=None):
    assert not late or partial
    assert not partial or out!=OUT
    entries=collect(folder,audit=not partial)
    src=(HERE/"impact.html").read_text()
    def safe(s):
        return s.replace("<",r"\u003c").replace("&",r"\u0026")
    raw=safe(json.dumps(entries,ensure_ascii=False,allow_nan=False,separators=(",",":")))
    grid=collect_grid(entries,NAMES,folder,late,not partial)
    payload=safe(json.dumps(grid,ensure_ascii=False,allow_nan=False,separators=(",",":")))
    mixes=load_mix(NAMES,late or folder,partial)
    mixset=safe(json.dumps(mixes,ensure_ascii=False,allow_nan=False,separators=(",",":")))
    warnings=load_warnings(folder,late or folder,grid,partial)
    warning_set=safe(json.dumps(warnings,ensure_ascii=False,allow_nan=False,separators=(",",":")))
    prefixes=load_prefix(NAMES,late or folder)
    points=safe(json.dumps(prefixes,ensure_ascii=False,allow_nan=False,separators=(",",":")))
    src=src.replace("%%prefix%%",(HERE/"prefix_view.html").read_text()).replace("%%prefixset%%",points)
    css="\n".join((HERE/(k+".css")).read_text() for k in ("impact","effect_grid","mix_view","warning_view","prefix_view"))
    script=(HERE/"impact.js").read_text().replace("%%crossjs%%",(HERE/"effect_grid.js").read_text())
    script=script.replace("%%mixjs%%",(HERE/"mix_view.js").read_text())
    script=script.replace("%%warningjs%%",(HERE/"warning_view.js").read_text())
    script=script.replace("%%prefixjs%%",(HERE/"prefix_view.js").read_text())
    src=src.replace("%%warning%%",(HERE/"warning_view.html").read_text()).replace("%%warnings%%",warning_set)
    src=src.replace("%%mix%%",(HERE/"mix_view.html").read_text()).replace("%%mixset%%",mixset)
    content=src.replace("%%style%%",css).replace("%%script%%",script).replace("%%data%%",raw).replace(
        "%%cross%%",(HERE/"effect_grid.html").read_text()).replace("%%gridset%%",payload)
    assert "%%" not in content
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(content,encoding="utf8")
    print(out,len(entries),"settings",sum(len(v["points"]) for v in entries),"variants",len(grid),"transfer rows",out.stat().st_size,"bytes")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--tables",type=Path,default=TABLES)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--partial",action="store_true")
    p.add_argument("--later",type=Path,help="Alternate directory for a subset preview")
    args=p.parse_args()
    build(args.tables,args.out,args.partial,args.later)
