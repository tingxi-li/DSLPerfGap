"""PR chronology and documented tradeoffs. Never infer silence from missing evidence."""
from book import EXP,TABLES,fmt,link,load,one,rows,tab

def comment(anchor,text):
    item,=[v for v in load(EXP/"timeline.csv") if v["record"].endswith(anchor)]
    assert item["period"]=="pre"
    return f'[{text}]({item["record"]})'


def discussion(b):
    if (TABLES/"timeline_summary.csv").exists():
        evidence(b)
    q=rows("ggml_cells",pr=28713,phase="direct",core=1)
    assert len(q)==17 and sum(int(v["harmed"]) for v in q)==3
    cases=[]
    for n,m in ((512,1),(513,1),(513,108),(513,109),(1024,2),(1025,2),(1025,108)):
        t,=[v for v in q if int(v["n"])==n and int(v["m"])==m]
        assert t["k"]=="8"
        cases.append((f"{n:,}",m,fmt(t["old_us"]),fmt(t["new_us"]),
                      fmt(t["ratio"],3),fmt(t["lower"],3),"是" if int(t["harmed"]) else "否"))
    a=comment("#issuecomment-6036986995","质疑单行结果")
    c=comment("#issuecomment-6039404710","提交者的回复")
    d=comment("#discussion_r4598586728","SGLang #47410")
    b.add("changes","review-repair","评审中已经改过一次，为什么还要补测？",f"""
    {link("ggml",28713,"llama.cpp #28713")} 的评审者{a}。按{c}，当时宽度不超过 512 时，即使只有一行也会转到双调排序。[评审中的修订](https://github.com/ggml-org/llama.cpp/commit/975bf8106dd4c8a91fe3bf754c9414d6813a69f9)在 DeviceTopK 可用时为单行恢复旧路径。

    ### 重新测量落地实现，固定 k = 8

    {tab("宽度|行数|旧 µs|新 µs|典型 r|确认下界|回归",cases)}

    在 A100 上，宽度 512 的单行新旧表现相同。把宽度改到 513，单行更快，但行数从 108 增到 109 时出现损失。保持两行，把宽度从 1,024 增到 1,025，同样有损失。这三个损失均在单点放行后的 16 个额外输入中。下界取两轮确认区间下端中较小者。

    **本机没有走评审改过的单行分支。** [落地源码](https://github.com/ggml-org/llama.cpp/blob/71ad0590f4808b6202f9213d166913858c73b1bc/ggml/src/ggml-cuda/top-k.cu#L27-L38) 在本机固定的 CCCL 3.3.2 下不启用 DeviceTopK。单行宽 512 仍走双调排序。本表直接调用落地版和主分支旧版，不能估算评审修复的收益，也不能声称维护者没见过多行结果。完整仓库性能组在本机直接调用时已经会报警。

    **另一个实例。** {d} 的提交者在评审中用 MI350X 检查了常规模式下批量 1 至 4 的解码，报告早期实现只达到主分支速度的 0.42 至 0.83 倍。随后根据批量和可用计算单元调整了启动规模。这个数字仅是评审记录。
    ""","TIMELINE.md timeline.csv timeline_labels.csv GGML.md ggml_cells ggml_gates",kind="dense")
    e=comment("#issuecomment-7468598909","同机复测")
    f=comment("#issuecomment-7736349017","后续复核")
    g=comment("#discussion_r4925420055","对短上下文代价的取舍")
    h=comment("#discussion_r3456855043","测试总时长")
    j=comment("#discussion_r3457621891","四个输入的边际开销")
    k=comment("#discussion_r3457842484","可接受的时长")
    m=comment("#discussion_r3457931295","保留理由")
    n=comment("#discussion_r3535460062","FlagGems #4579")
    a=comment("#issuecomment-3369085911","vLLM #26234")
    b.add("changes","review-compromise","公开评审如何取舍耗时和覆盖范围",f"""
    {link("vLLM",60317)} 的参与者在 RTX PRO 6000 Server Edition 上做了{e}。下面摘取评审中按各自主分支归一的结果。混合批包含一条长度 2,048 的请求和 31 条单 token 请求。数值是新旧耗时比。

    {tab("评审中的工作负载|早期 7a60a7|修订 8dc1c3",[
          ("全局注意力，混合批，8k","1.111","1.000"),
          ("全局注意力，预填充，2k 至 16k","0.76","0.76"),
          ("滑窗注意力，混合批，8k","0.718","0.717"),
          ("滑窗注意力，预填充，2k 至 16k","0.63–0.64","0.63–0.64")])}

    {f}中，全局层混合批依然接近持平。评审也有{g}。各版本的基准修订可能不同。这组数字来自上游，不进入 A100 计时或跨设备复现。它展示了只看预填充时很难发现的一处改动。

    ### 增加四个输入，值不值得多等五至七秒？

    {link("FG",4267,"FlagGems #4267")} 的评审先问到{h}。提交者估计{j}约 5 至 7 秒，全部约 21 至 23 秒。评审认为必要时 30 秒以内是{k}。{m}是原有测试少了两条路径，一条预填充时收集更多缓存，另一条解码时仅访问近期窗口。这些是具体讨论中的时间，不能直接当成其他项目的预算。

    {n} 采取了另一种办法。常规组从十个新增压力输入缩成五个代表性索引场景，更大的输入留在本地。{a} 的评审则提醒，依据单台机器的性能曲线写死分支门槛可能无法迁移。

    **对本研究的约束。** 同时报告输入数、增量时间和确认成本。提出分支保护条件时，应先写清适用范围，下一台机器重新验证。
    ""","TIMELINE.md timeline.csv timeline_labels.csv CHARGE.md",kind="dense")


def evidence(b):
    out=[]
    get=lambda sample,scope: one("timeline_summary",sample=sample,scope=scope)
    inv=lambda scope:get("inventory",scope)
    for scope,label in (("all","全部"),("body_numeric","正文有数字"),("numeric","有日期的讨论有数字"),
                        ("pair","讨论有两端数值"),("reported_slow","有变慢记录"),
                        ("drop_reported_slow","移除这些记录所在 PR"),
                        ("drop_both","再移除所有宽松匹配")):
        out.append((label,inv(scope)["attempted"],*(get(name,scope)[f] for name in ("early","review") for f in ("admitted","harm"))))
    assert inv("numeric")["attempted"]=="19" and inv("pair")["attempted"]=="12"
    assert inv("reported_slow")["attempted"]=="13"
    assert inv("new_numeric")["attempted"]=="3"
    b.add("changes","review-evidence","哪些数字在合并前已经能找到？",f"""
    从 174 项提交中，171 项返回了公开讨论，共 2,658 条。以 GitHub 合并时间或 Git 落地时间为界。1,740 条在界前创建且最后更新也在界前，840 条评审提交缺少编辑时间，6 条有跨界更新，72 条创建得更晚。PR 正文可能事后编辑，另列。

    ### 把讨论与本机复测按 PR 对齐

    {tab("筛选|PR 数|A–F 放行|回归|I–M 放行|回归",out)}

    行之间可重叠。两栏回归均指对应放行 PR 在本机确认回归。**有日期的讨论**仅用时点可核对的评论。按确定的词和数字格式筛出 259 条候选，排除标识为机器人的账号。19 项出现定量比较，其中 3 项在正文没有找到同类数字。12 项有前后数值，4 项含算子级数字，9 项含模型级数字，1 项两者都有。其他账号发言也可能来自协作者或自动生成。

    **有变慢记录**合并正文、评论与缺少编辑时间的评审，计入早期草稿、不同设备、很小或尚有争议的损失。末行进一步移除所有含宽松关键词、表达风险或曾经调整方案的 PR，连“未发现回归”也移除。这样做会丢掉有用的反例。

    这是看到部分结果后按规则筛选、单次辅助阅读的敏感性分析。图片、外链和未命中表述都可能漏掉。无法凭一条评论判断当时测了哪些版本，也无法凭没有标注推断未做测试。
    ""","TIMELINE.md timeline.csv timeline_labels.csv timeline_summary timeline_prs",kind="dense")
