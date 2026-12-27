"""Disjoint llama.cpp sample, censoring and TOP_K deployment evidence."""
from statistics import median
from book import rows,one,link,fmt,pct,tab,yes

C="ggml_cells"
T="ggml_gates"
P="ggml_policies"
R="https://github.com/ggml-org/llama.cpp/"
MAIN="71ad0590f4808b6202f9213d166913858c73b1bc"
SRC=R+"blob/"+MAIN+"/ggml/src/ggml-cuda/top-k.cu"
TEST=R+"blob/"+MAIN+"/tests/test-backend-ops.cpp"
OPS={10441:"Argmax",15132:"行求和",15715:"RMS 与乘法",18343:"前缀和",18362:"前缀和",18930:"索引排序",
     25929:"按行取值",28713:"Top‑K",33137:"BF16 RMS"}


def val(n,m,k,phase="direct"):
    return one(C,pr=28713,n=n,m=m,k=k,phase=phase)


def study(b):
    table=[]
    for p,name in OPS.items():
        q=one(T,pr=p,gate="anchor")
        a=one(C,pr=p,phase="direct",dev=1)
        allcases=rows(C,pr=p,phase="direct")
        ok=yes(q,"eligible")
        label="通过" if yes(q,"primary") else "未过" if ok else ("撤出" if p==18930 else "数值失败")
        table.append((link("ggml",p,"#"+str(p)),name,f'{int(a["n"]):,} × {a["rows"]}',
                      f"{sum(yes(r,'valid') for r in allcases)} / {len(allcases)}",
                      fmt(q["speed0"],2)+"×" if ok else "—",label,
                      q["harmful_inputs"] if yes(q,"primary") else "—"))
    assert sum(yes(q,"primary") for q in rows(T,gate="anchor"))==4
    assert sum(yes(q,"stable") for q in rows(T,gate="anchor",eligible=1))==4
    assert len(rows(C,phase="direct"))==439 and len(rows(C,phase="direct",valid=1))==413
    b.add("changes","ggml","新增推理引擎的九个按行操作改动",f"""
    **扩展 I。** 在 [llama.cpp]({R}tree/237d04487aef89b40e1b564bda5843308ac71b48) 选定 12 个 CUDA 文件，检查第一父提交历史。105 个提交中有 12 个标题匹配，排除仅改构建、保护条件或针对其他架构的 3 个。对余下 9 个 PR 取合并与前一个版本的原始编译单元，经项目启动函数调用。

    {tab("PR|操作|开发宽度 × 行数|有效 / 全部|首轮|门槛|慢 / 16",table,"llrrrcr")}

    数值列覆盖 439 项，413 项有效。每个改动预选一个开发输入，另有 16 个候选和数量不等的补充输入。行数含更高维度的乘积，按行取值用输出行数。初筛用直接调用，4 个通过的输入都在后两轮再次通过。3 个未过门槛的改动保留计时，未在“放行后”分母中计数。

    ### 这次只有一个放行后的回归 PR

    对有效且放行的 4 个改动，只有 Top‑K 的 3 项留出输入确认回归。只测仓库性能参数，Top‑K 就会在模拟门槛被拦下。对可完成的仓库组，只有 Argmax 与行求和放行，未发现额外回归。风险依赖开发者究竟测了什么。

    代码保留 GGML 的 CUDA 上下文和临时分配，预分配输入输出。此组关闭 CUDA 图构建选项，按 API 逐次调用。后续以完整项目构建复核 Top‑K。这里的参数是研究者代理输入，没有假定开发者只测了一项。
    ""","GGML.md ggml_frame.csv ggml_revisions.csv ggml_origins.csv ggml_gates ggml_cells",kind="dense")

    focus=rows(C,pr=28713,phase="direct")
    assert len(focus)==len([x for x in focus if yes(x,"valid")])==204
    assert sum(yes(z,"harmed") for z in focus)==27
    repo=[x for x in focus if int(x["repo"])]
    assert len(repo)==171 and sum(yes(z,"harmed") for z in repo)==17
    assert len(rows(C,pr=28713,phase="graph"))==129
    matrix=[(n,*(fmt(val(n,m,8)["ratio"],3) for m in (1,2,108,109))) for n in (512,513,1024,1025)]
    selected=[]
    for x in focus:
        if yes(x,"core") and (yes(x,"harmed") or yes(x,"dev")):
            selected.append((x["n"],x["m"],x["k"],fmt(x["old_us"],1),fmt(x["new_us"],1),
                             pct(x["ratio"],1),fmt(x["lower"],3)))
    b.add("changes","ggml-topk","Top‑K 单点放行，仓库性能组拦下",f"""
    {link("ggml",28713,"llama.cpp #28713")} 更改多个分支的选择。实际 PR 提到开启图的测量和 1,027 个形状。[合并版本的性能测试]({TEST}#L12213-L12256)里可以定位 173 项，去重为 171 项。本页另选其中的单行、宽 151,936、k = 40 作为开发代理，直接调用。

    ### 固定 k = 8，改变宽度和行数

    {tab("每行宽度|1 行|2 行|108 行|109 行",matrix)}

    表内是三轮中位 r。按[源码]({SRC}#L299-L336)，在本机 108 个 SM 上，宽度为 513 或 1,024 且有 2 到 108 行时，仍可走双调排序。到 109 行时转入基数选择。宽度继续增到 1,025 时，2 到 108 行的分支也随之改变。真实作用取决于新旧两端。

    {tab("宽度|行数|k|旧 µs|新 µs|耗时变化|较小下界",selected)}

    ### 把同一规则用在整张性能表

    171 项首轮平均加速 1.666×，但最差 r 为 2.028，已有 17 项确认回归。三次都无法越过限制最差项的门槛。三个留出回归不在这 171 项中，仍属于额外发现。

    所有 204 项直接调用都通过索引集合核验，27 项确认回归。图回放有 129 项可比。余下 75 项因构建未启用捕获保护而留空。两类测量不能用不同的分母直接比较检出率。
    ""","ggml_inputs.csv ggml_gates ggml_cells ggml_skipped GGML_AMENDMENT.md",kind="dense")


def budget(b):
    policies=(("minimum","从小到大"),("maximum","从大到小"),("extremes","大小交替"),
              ("boundary","边界优先"),("path","路径优先"),("uniform","随机无放回"))
    table=[]
    for method,name in policies:
        group=[one(P,subset="primary",policy=method,budget=j,unit="queries") for j in (1,2,3,5)]
        assert all(int(x["harmful"])==1 and not float(x["false"]) for x in group)
        table.append((name,*(fmt(100*float(q["located"]),1)+"%" for q in group),fmt(group[2]["mean_s"],3)))
    table2=[]
    a=rows(C,pr=28713,phase="direct",core=1,dev=0)
    for name,title in policies[:-1]:
        s=sorted(a,key=lambda q:int(q[name]))
        cells=[f'{r["n"]} × {r["m"]}' for r in s[:3]]
        table2.append((title,*cells,next(i+1 for i,q in enumerate(s) if yes(q,"harmed"))))
    b.add("testing","ggml-cost","同预算的策略到了新项目还有效吗？",f"""
    保持前文规则，在通过单点门槛的四个 llama.cpp 改动上运行。每项有 16 个候选，唯一确认回归的 PR 有 3 个正例。百分比为首次报警落在确认输入的概率。固定顺序的结果只能取 0 或 1，随机组用全部无放回抽样的精确期望。

    {tab("排序|预算 1|预算 2|预算 3|预算 5|预算 3 平均秒",table)}

    时间取第 0 轮实测工作量，在首次报警处停止。包含输入构造、校验、两类计时、对照和遥测，因而会高估只做直接调用的成本。四个放行 PR 在这些预算下均未出现误报。

    ### 单看 Top‑K 的前三项

    {tab("排序|第一项|第二项|第三项|首个真回归名次",table2,"llllr")}

    优先边界与从大到小都在第三项命中。后者在其他 PR 上花费较多，两者平均时间相差近四倍。路径优先在看到一个分支后转去其他分支，无法保证把这个分支内部的行数也覆盖到。

    跨项目测试保留了一次正例，谈不上策略胜出。若排除有图捕获中断的 Top‑K，三项放行改动均无确认回归，召回率无定义。应将预算结果与主组、独立历史组分别保留。
    ""","ggml_policies ggml_strategy ggml_inputs.csv design.py policies.py",kind="dense")


def audit(b):
    rows1=[]
    for arm,title in (("pre","前项旧端，常规"),("early","前项旧端，强制备用"),
                    ("late","前项新端，强制备用"),("old","后项旧端，常规"),
                    ("new","后项新端，常规"),("fixed","同步修复后，常规"),
                    ("fixed_fallback","同步修复后，强制备用")):
        errs=[sum(int(x["ref_bad"]) for x in rows("ggml_scan_checks",arm=arm,phase=p)) for p in ("direct","graph")]
        assert all(sum(int(x["draws"]) for x in rows("ggml_scan_checks",arm=arm,phase=p))==780 for p in ("direct","graph"))
        rows1.append((title,*errs))
    b.add("audit","ggml-missing","两个撤出项和一组缺失的图回放",f"""
    **索引排序。** {link("ggml",18930)} 的首轮在旧端出现索引不一致，随后 CUDA 报错。终止该 PR 的性能实验，19 项全部撤出。原始日志保留在受中断尝试的目录中。错误在异步执行时报告，不能据此断言具体触发语句。

    **Top‑K。** 首轮在旧实现捕获多行排序时中断。图支持关闭时缺少[捕获分支]({R}blob/a11f57ba93797579a5d1855ee216a31f10242676/ggml/src/ggml-cuda/argsort.cu#L80-L145)。放弃整个部分文件并暂停其余轮次。记录修改后，用原二进制和种子重启三轮，保留全部直接输入，排除该路径的全部图调用。

    ### 额外的前缀和核验

    {link("ggml",18343)} 的改动在常规路径上未放行。{link("ggml",18362)} 的开发输入看似能加速，但 16 个留出输入中有 7 个未通过输出比较。已知有[后续同步修复]({R}pull/18448)，在首次测量前就把后者限定为诊断项。下表对 26 项连续输入各做 10 次抽取，三轮合计每格 780 次，报告与参考结果不符的次数。

    {tab("前项 #18343，后项 #18362|直接错误|图回放错误",rows1)}

    这里保留输入布局，仅在指定源码中关闭可选 CUB 路径。修复后的两种路径在本次抽样都通过。修复和最初的性能改动合在一起，常规路径在 26 项中有 19 项确认加速。不能把这份速度归给发生不一致的版本，两项有已知同步问题的实现均未在诊断中计时。
    ""","GGML_AMENDMENT.md attempts/ggml/README.md ggml_scan_checks ggml_scan_cases ggml_scan_build.py",kind="dense")
