"""Observed eight-call sequences and previous full-replacement forecasts."""
from math import ceil,floor,isclose

from book import TABLES,EXP
from effect_grid import read_csv

PANELS=dict(tiny=("vllm-project/vllm","分页注意力","查询 2","查询 1","同一批 MultiNews 文本。总长 2048，前缀随查询长度调整。"),
            resnet=("linkedin/Liger-Kernel","GroupNorm","批 1","批 16","224 × 224 输入，替换全部 53 处。批 1 使用对应 16 张图片中的第一张。"),
            q3=("InternLM/lmdeploy","分页解码","总长 4096","总长 65","单 token 解码。两个长度使用同一篇 VCSum 文档的前缀。"),
            qwen=("flashinfer-ai/flashinfer","Top‑P","p = 0.8","p = 1","批 16，128 个历史 token。显式调用概率归一化，未计入抽样。"))
MEASURES=("new","route","route_vs_new","aa","order_old","order_aa","order_new","order_route","order_effect")
LABELS=("sign","material","model","contrast","style")
NUMERIC=("pct","delta","old_us","mean_pct","mean_delta","prior_pct","prior_delta","same_pct","same_delta",
         "prior_error","same_error","max_drift","low","high","screen","run1","run2","per_forward","forecast_gap")


def classify(valid,stable,lo,hi,margin):
    assert lo<=hi
    if not valid or not stable:
        return "unstable" if valid else "invalid"
    return "higher" if lo>margin else "lower" if hi< -margin else "inside" if -margin<=lo and hi<=margin else "unresolved"


def cell(row):
    converted={k:row[k] for k in LABELS}
    converted.update({k:float(row[k]) for k in NUMERIC})
    converted.update({k:int(row[k]) for k in ("pr","k","valid","stable")})
    u=converted
    assert u["stable"]==int(u["max_drift"]<1.)
    assert u["low"]<=u["pct"]+1e-10 and u["pct"]<=u["high"]+1e-10
    assert isclose(u["pct"],(u["run1"]+u["run2"])/2,abs_tol=1e-10)
    assert isclose(u["delta"],u["per_forward"]*8)
    for margin,key in enumerate(("sign","material")):
        assert u[key]==classify(u["valid"],u["stable"],u["low"],u["high"],margin)
    return converted


def load_mix(names,folder=TABLES,subset=False):
    ans={}
    for model,(repo,op,left,right,tip) in PANELS.items():
        key="mix_decode" if model=="q3" else "mix"
        if subset and not (folder/(key+"_effects.csv")).exists():
            continue
        def rows(category):
            return [t for t in read_csv(folder,key+"_"+category) if t["model"]==model]
        effects=[cell(t) for t in rows("effects")]
        if subset and not effects:
            continue
        old,new=[q for q in read_csv(EXP,key+"_forecasts") if q["model"]==model]
        assert old["endpoint"]=="0" and new["endpoint"]=="1"
        pr=int(old["pr"])
        assert all(t["pr"]==pr for t in effects)
        a,b=[float(v["delta"]) for v in (old,new)]
        length=[float(v["old_us"]) for v in (old,new)]
        balance=-a/(b-a)
        assert a<0<b and min(length)>0
        assert len(effects)==81
        data={(t["contrast"],t["style"],t["k"]):t for t in effects}
        assert len(data)==len(effects)
        for c in MEASURES:
            for k in range(9):
                for style in ("spread","group"):
                    item=data.get((c,style,k))
                    assert bool(item)==((not c.startswith("order_") or style=="group") and
                                         (style=="spread" or 2<=k<=6))
                    if not item:
                        continue
                    expected={"new":a*(8-k)+b*k,"route":a*(8-k),"route_vs_new":-b*k}.get(c,0)
                    assert isclose(item["prior_delta"],expected,abs_tol=1e-8)
                    assert isclose(item["prior_pct"],100*expected/(length[0]*(8-k)+k*length[1]),abs_tol=1e-8)
        checks=rows("checks")
        assert len(checks)==1728
        bad={(t["run"],t["group"],t["slot"],t["endpoint"]) for t in checks if not int(t["valid"])}
        for t in effects:
            assert bool(t["valid"])==(not any(t["k"]>0 if int(endpoint) else t["k"]<8 for *_,endpoint in bad))
        for row in rows("crossings"):
            k,l=floor(balance*8),ceil(balance*8)
            assert isclose(float(row["p"]),balance) and (int(row["below"]),int(row["above"]))==(k,l)
            assert (row["at_lower"],row["at_upper"])==tuple(data["new","spread",x][row["criterion"]] for x in (k,l))
        # Read the canonical PR identity from the deployed pair before exposing a link.
        url=f"https://github.com/{repo}/pull/{pr}"
        if not subset:
            a_pr,=[row for row in read_csv(folder,"model_pairs") if row["rule"]=="primary" and
                   row["model"]==model and row["mixed"] and int(row["pr"])==pr]
            assert a_pr["url"]==url
        ans[model]=dict(name=names[model],model=model,pr=pr,url=url,op=op,left=left,right=right,note=tip,balance=balance,
                        anchor=[a,b],prior_old=length,checks=len(checks),bad_inputs=len(bad),
                        failed=sum(t["valid"]=="0" for t in checks),cells=effects)
    assert subset or len(ans)==4
    return ans
