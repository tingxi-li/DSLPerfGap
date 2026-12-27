"""Short, inspectable links from principal alerts to independent claims."""
from argparse import ArgumentParser
from collections import Counter, defaultdict

from book import HERE, fmt, one, rows
from explorer import attach_evidence, attach_models, payload, TABLES as SOURCE_TABLES

OUT=HERE/"CASES.md"
OPS={
    6818:("TensorRT‑LLM","MoE 路由","主机包装与 Git 复测","host"),
    2752:("FlashInfer","Top‑P","每行块数","air-blocks"),
    1112:("Liger","GroupNorm","分块与尺寸信息","gn-tile"),
    13321:("vLLM","INT4 MoE","投影与清零","moe-clear"),
    16828:("vLLM","分页注意力","V 布局与读取路径","kv-interaction"),
    20331:("vLLM","INT8 量化","读取宽度","vread"),
    952:("FlagGems","Argmax","归约轴和调用者","wan"),
    12859:("FlagGems","Any","归约提前结束","any-control"),
    28713:("llama.cpp","Top‑K","图捕获与排序","topk-multi"),
    4012:("ORT","OneHot","先清零再稀疏写入","onehot-clear"),
    4989:("ORT","GatherElements","每线程元素数","gather-work"),
    11053:("ORT","Tile","线程分工与上游修复","tile-switch"),
    46170:("PyTorch","GroupNorm","归约线程数","joint-reverse"),
    122970:("PyTorch","Softmax","线程块与共享内存","soft-evidence"),
    144679:("PyTorch","Softmax","调度与寄存器路径","soft-crossed"),
    43354:("PyTorch","Repeat","重复次数与分工","packing-block"),
    151917:("PyTorch","Gather","输入条件与布局","lanes-matched"),
    3465:("LMDeploy","预填充","预填充路径","lm-prefill"),
    4529:("LMDeploy","专家索引","显存开销与短输入","dispatch-data"),
}
HOME="../../work/merge-explorer.html"
MODEL="../../work/model-impact.html"
REPORT="../merge_study_zh.md"
TABLES="../../experiments/merge/results/tables"


def row(*fields):
    return "| "+" | ".join(map(str,fields))+" |"


def show():
    selected={r["url"]:r for r in rows("change_index")}
    data=[z for z in selected.values() if z["admitted"]=="1" and int(z["alarms"])]
    assert len(data)==len(OPS)==19 and {int(r["pr"]) for r in data}==set(OPS)
    tests=defaultdict(list)
    for t in rows("workload_index",in_denominator=1):
        if t["alarm"]=="1":
            tests[t["url"]].append(t)
        else:
            assert t["confirmed"]=="0"
    assert sum(map(len,tests.values()))==43
    assert sum(int(t["confirmed"]) for h in tests.values() for t in h)==38
    yield """# 从一个回归输入查到整模

[主要结果](README.md)　[逐个测试](../../work/merge-explorer.html)　[逐个模型](../../work/model-impact.html)　[复核说明](../../experiments/merge/RESULT_INDEX.md)

## 哪些输入在两次复测里都回归了？

125 个已放行 PR 的 1,533 个留出输入中，43 个首轮报警，分属 19 个 PR。链接数字是原始输入编号，**点编号看这个输入三轮的成对耗时和参数**。其中 38 个在两轮确认进程中的新旧耗时比区间下界都超过 1.20，分属 18 个 PR。38 个确认输入在首轮均报过警。这里用的是已测完整清单。

开发加速比按旧版耗时除以新版耗时表示。报警列方向相反，列出第 0 轮增时比例最高的输入的新旧耗时比。未复现指该输入缺少两轮同时超过门槛的证据。最后一列链接到独立的后续诊断，所用输入和判据可能与初筛不同。

| 组 | PR 与操作 | 开发加速 | 报警最大比 | 确认 / 留出 | 确认的输入 | 未复现 | 诊断 |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- |"""
    for r in data:
        repo,op,label,anchor=OPS[int(r["pr"])]
        link=f'[{repo} #{r["pr"]}](<{r["url"]}>) · {op}'
        vals=sorted(tests[r["url"]],key=lambda x:int(x["index"]))
        assert len(vals)==int(r["alarms"]) and sum(int(t["confirmed"]) for t in vals)==int(r["losses"])
        assert float(r["alert_ratio0"])==max(float(x["ratio0"]) for x in vals)
        address=HOME+"#case~"+r["url"].removeprefix("https://github.com/")+"~"
        def links(value):
            return "　".join(f'[{t["index"]}]({address}{t["index"]})' for t in vals if t["confirmed"]==value) or "—"
        yield row(r["frame"],link,fmt(r["speed0"])+"×",fmt(r["alert_ratio0"],3),
                  r["losses"]+" / "+r["held"],links("1"),links("0"),f"[{label}]({REPORT}#{anchor})")
    v=one("workload_index",frame="M",pr=3465,index=3)
    yield f"""
A 组的六项以公开提取实现为起点。换回 [Git 源码]({REPORT}#transport)后，五项在相同输入上仍有回归。TensorRT‑LLM #6818 的三项损失未能这样复现。I 组用直接计时，其余后批 J–M 用图回放。ORT 表示 ONNX Runtime。

**一次报警没有复现的例子。** LMDeploy #3465 的输入 3 在第 0 轮比旧版慢 {fmt((float(v['ratio0'])-1)*100)}%。两轮复测的耗时比分别为 {fmt(v['ratio1'],3)} 和 {fmt(v['ratio2'],3)}，两轮下界为 {fmt(v['lo1'],3)} 和 {fmt(v['lo2'],3)}。该 PR 没有其他报警。

## 同一个 PR 在哪些模型设置上变慢？

下表把 RQ1 全部 174 个 PR 与 RQ3 两批主要模型实验按链接连接，保留所有 20 项有整模实验的 PR。**只按改动身份关联。** 算子留出输入与模型实际调用不同。算子回归线为 +20%，整模为 ±1%。同一 PR 也可能通过不同来源进入两次测量。

点击 PR 名进入对应模型组，查看实际输入、单处与全换结果及排除原因。模型页还保留单列的诊断和另一种注意力实现，本表只用两批主分析的 541 个设置。每个数字是一种设置，重复使用同一模型、权重或输入不增加独立 PR 数。

| 批次 | 进入模型的 PR | 算子决定 | 模型实现 | 全换变快 | 界内 | 变慢 | 未定 | 排除 | 总计 |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |"""
    grouped=defaultdict(list)
    for rec in rows("deployment_warning_settings",rule="primary"):
        grouped[rec["url"]].append(rec)
    assert len(grouped)==20 and sum(map(len,grouped.values()))==541
    panels=payload(SOURCE_TABLES)
    attach_evidence(panels,SOURCE_TABLES)
    attach_models(panels,SOURCE_TABLES)
    links={t["evidence"]["url"]:t["deployments"] for t in panels if "deployments" in t}
    stats=Counter()
    for url,r in selected.items():
        if url not in grouped:
            continue
        records=grouped[url]
        panel,={t["panel"] for t in records}
        batch="首批" if panel=="first" else "后批"
        origin,={t["model_source"] for t in records}
        assert origin in ("git","extracted")
        counts=Counter(t["label"] for t in records)
        n=sum(counts[k] for k in ("faster","inside","slower","unresolved"))
        assert n==sum(t["status"]=="eligible" for t in records)
        changed,={int(t["source_changed"]) for t in records}
        evidence=("Git" if origin=="git" else "提取")+(" ＊" if changed else "")
        summary={"confirmed":"放行后回归","no_confirmation":"放行未确认","below_gate":"未放行"}[r["state"]]
        if r["admitted"]=="1":
            stats["admitted"]+=1
            if r["state"]=="confirmed":
                stats["case"]+=1
                stats["harm"]+=int(counts["slower"]>0)
                stats["both"]+=int(counts["slower"]>0 and counts["faster"]>0)
            elif counts["slower"]:
                stats["extra"]+=1
                assert r["pr"]=="3510"
        label=OPS[int(r["pr"])][0] if int(r["pr"]) in OPS else r["repository"].split("/")[-1]
        name=f'{label} #{r["pr"]}'
        d=links[url]
        factor=2 if r["pr"]=="16828" else 1
        assert d["series"]==panel and d["total"]==len(records)*factor
        view="distinct" if panel=="first" else "later"
        target="~".join((MODEL+"#grid",view,r["pr"],"all","","","","all",d["selection"]))
        yield row(batch,f'[{name}]({target})',summary,evidence,
                  *(counts[k] for k in ("faster","inside","slower","unresolved")),len(records)-n,len(records))
    assert (stats["admitted"],stats["case"],stats["harm"],stats["both"],stats["extra"])==(17,9,7,5,1)
    yield f"""
＊ 表示从 RQ1 的提取实现换成历史 Git 版。排除包括路径未执行、数值未通过或旧版对照不稳定。未定表示方向证据不足。模型页默认先列可比设置。切换筛选可以查看排除的输入。

**同一 PR 的两种方向。** 这 20 个 PR 中有 17 个在 RQ1 放行，9 个在算子留出输入上确认回归。其中 7 个至少有一个整模设置变慢，5 个同时还有整模设置变快。另 9 个有算子回归的 PR 没进这两批模型主分析。以上计数不能外推到未测 PR 或部署负载。

- [PyTorch #43354]({REPORT}#gat-transfer) 的 3 个算子回归，在基于 Cora 图的适配前向中没有对应的大幅拖慢。四种设置的整模差异都落在 ±1% 内。
- [LMDeploy #3510]({REPORT}#lm-decode) 的 16 个补测输入没有报警，但单词元解码的 5 个整模设置确认变慢。另有 4 个确认加速。该 PR 还要区分后端、历史长度及实际调用频次。

[PR 表]({TABLES}/change_index.csv)　[输入表]({TABLES}/workload_index.csv)　[整模表]({TABLES}/deployment_warning_settings.csv)　[确认流程]({REPORT}#measurement)　[模型范围]({REPORT}#warning-scope)
"""


def build(check=False):
    result="\n".join(show()).strip()+"\n"
    if check:
        assert result==OUT.read_text(encoding="utf8")
    else:
        OUT.write_text(result,encoding="utf8")
    print(OUT,"43 alert links, 19 alerted PRs, 20 model PRs")


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--check",action="store_true")
    build(cli.parse_args().check)
