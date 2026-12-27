"""Independent source cohorts and CI evidence."""
from book import link, one, rows, tab, fmt, yes


def history(b):
    studies=[
        ("B","FlagGems","34","26","20","2","5 / 240"),
        ("C","FlashInfer","6","6","3","0","0 / 36"),
        ("D","注意力文件历史","14","14","9","0","0 / 108"),
        ("E","新增 CUDA","5","5","3","0","0 / 36"),
        ("E","重测 #20331","1","1","1","1","3 / 12")]
    b.add("changes","history","换用独立 Git 实现，仍有两处反转",f"""
    找到原始仓库中的父提交和合并提交，用同一软件环境重放新旧实现。这组对照补上提取代码可能与真实路径不同的缺口。B 至 E 按不同来源取样，内部也有相邻改动和共享代码，分列结果。

    {tab("组|改动来源|尝试|完整|放行|回归 PR|回归／额外项",studies,"llrrrrr")}

    ### B　从 FlagGems 历史找独立案例

    从 38 个候选中预先排除 4 个。尝试 34 个，每个 1 个开发输入和 12 个额外输入。7 个未能通过全部预检，另有 {link("FG",1174)} 虽通过最初预检，正式筛查时新端与参考结果不符，撤出整个比较。所有未完成项保留原因，未更换输入。

    {link("FG",952)} 和 {link("FG",12859)} 分别改动 argmax 和 any。开发输入都是 4096 × 4096、末轴归约，换成 4097 × 256、首轴归约，耗时分别达到 **2.50 倍、14.50 倍**。排除可选接口等 4 类特殊比较后，仍为 2/19。两项同属一个项目、具有相似归约布局。

    ### C 至 E　加入反例和不通过门槛的改动

    C 使用 FlashInfer 的真实分派器。D 从三个注意力文件的 203 条历史记录筛出 34 个标题匹配 PR，再保留目标 API 和设备上的 14 个。两组均未确认放行后的额外回归。

    E 采用整组开发输入门槛。{link("vLLM",19233)} 的开发加速 1.096×，未放行，即使另有两个回归输入也不纳入主计数。其后续 {link("vLLM",20331)} 用 Git 实现重测确认了回归。它在 A 中已计数。
    ""","HISTORY.md WITHDRAWAL.md DISPATCH.md LINEAGE.md NATIVE.md preflight_counts native_prs")

    cases=rows("pitch_cases",mode="api",base="old")
    data=[(x["rows"],x["width"],x["pitch"],x["ci"] or "—",fmt(x["speedup"],3),
           x["old_nodes"]+" → "+x["new_nodes"]) for x in cases if x["ci"] or
          (x["rows"]=="128" and int(x["pitch"])==int(x["width"])+1)]
    assert len(data)==7
    logA="https://github.com/flagos-ai/FlagGems/actions/runs/51293010118/job/158449030144"
    logB="https://github.com/flagos-ai/FlagGems/actions/runs/49967758541/job/158267704167"
    req="https://github.com/flagos-ai/FlagGems/blob/cf7f57a453a7c0187b9939a2824d209cc9b1c1b3/benchmark/conftest.py#L935-L962"
    b.add("changes","ci","绿色 CI 能证明做过性能比较吗？",f"""
    按 PR 的 head 提交查找公开的 GitHub Actions。A 至 E 去重后 119 个 PR 中，50 个能找到成功运行，5 个的抽查任务名称匹配性能关键词。脚本可能把基准封装在单元测试中，日志也可能过期。缺少记录的情况标为未知。

    **同一个测试脚本能做不同的事。** [FlagGems #12859 的日志]({logA})记录了 24 个测试通过、3 个跳过，随后对 any 的 3 个检查通过。[对应的检查条件]({req})要求检测到内核启动。无法由此推出前后耗时都被测过。

    [#11370 的任务]({logB})则留下了四行 BF16 耗时。比较对象为先制作连续副本再做 RMSNorm。我们在 A100 上重放同一尺寸，并直接对照真实父提交。表内加速为倍数，节点数来自图捕获，行距以元素计。

    {tab("行数|宽度|行距|CI 加速|A100 对父版|内核节点数",data,"rrrrrc")}

    **一个额外元素的测试。** 最后三行固定 128 行，在每行末尾多留一个元素。宽度 4096 时，去掉副本后加速约 1.57×。到 4097 时，两端都捕获到两个内核节点，时间接近持平。这里揭示的是收益范围，没有把收益消失记成超过 20% 的回归。

    抽查 23 个成功的 FlagGems 单元测试工作流，仅 5 个返回相关任务日志文本。不能从两条可读记录外推项目整体是否强制执行性能标准。
    ""","CI.md FIELD.md ci_observations ci_12859.csv ci_rms.csv pitch_cases")

    job="https://github.com/sgl-project/sglang/actions/runs/26234287215/job/77430720186"
    base="https://github.com/sgl-project/sglang/blob/e27d4fb70f33d6a86533a5dc3e14114c480b4d2f/"
    b.add("changes","ci-path","同一套基准，在 CI 中漏掉了新分支",f"""
    {link("SGL",25775,"SGLang #25775")} 优化了 512 个专家的路由。[性能任务]({job})使用[工作流中的 CI 配置]({base}.github/workflows/pr-test-sgl-kernel.yml#L68-L113)。[对应脚本]({base}sgl-kernel/benchmark/bench_moe_topk_softmax.py#L139-L220)在该模式下只测 128 个 token、32 个专家、top‑2。这一行无法触发改动路径。

    ### 复用原基准的完整参数表

    固定 FP32 正态随机 logits，保留脚本的计时器，再在 A100 上增加配对图重放、节点计数与输出检查。240 个参数组合中，40 个能触发从两个节点变为一个节点的改动，其余 200 个为负对照。

    {tab("范围|组合|数值通过|确认加速|确认回归",[
        ("CI 的单项，包含于负对照",1,1,0,0),
        ("负对照合计",200,200,0,0),
        ("512 个专家的新路径",40,37,37,0),
        ("脚本完整网格",240,237,37,0)])}

    在两种图重放条件下，37 个数值通过的新路径输入都能确认加速，200 个对照无一达到 1.10×。使用脚本计时器，CI 输入三轮加速均约为 1.00×。**成功运行一条性能用例，仍可能完全没有测到改动。**

    ### 为什么三项没有进入速度结论

    数值差异重放在三个参数组合的四次运行中重现，涉及相同原始 logit。两次改变专家顺序，另两次连选出的专家集合都改变。权重通过容差，ID 未完全匹配，保留为数值不一致。完整网格不通过本研究的全部输入正确性要求。

    [单元测试]({base}sgl-kernel/tests/test_moe_topk_softmax.py)含 512 专家设置，作者也在 PR 中单列性能结果。这里的缺口特指脚本的 CI 性能分支。E 组另用避免并列的输入和公开 13 组 token 数测量，两个实验不混算。
    ""","CI.md ROUTER_CHECKS.md router_by_path router_cases router_discrepancies")


def replication(b):
    cases=rows("replication/prs")
    assert sum(int(r["primary"]) for r in cases)==1 and sum(int(r["n_harm_all"]) for r in cases)==0
    stats=[]
    for r in cases:
        detail=rows("replication/pairs",pr=r["pr"])
        assert len(detail)==13 and all(yes(x,"valid") for x in detail)
        gains=[1/float(x["ratio"+p]) for x in detail for p in ("1","2")]
        stats.append((link("bnb" if r["pr"]=="1746" else "FLA",r["pr"]),fmt(r["dev_gain"],3),
                      r["n_valid"],r["n_exact"],r["n_gain_all"],r["n_harm_all"],
                      fmt(min(gains))+" 至 "+fmt(max(gains))))
    gate=one("replication/gates",pr=1746)
    assert yes(gate,"accepted") and gate["n_held"]=="8"
    settings=[]
    for i,title in ((1,"1024²"),(2,"2048²"),(3,"4096²"),(4,"8192²"),(0,"16384²"),
                    (8,"4096²，改为 FP4"),(11,"4096²，输出 FP32"),(12,"4096²，重复 0x77")):
        q=one("replication/pairs",pr=1746,index=i)
        settings.append((title,fmt(1/float(q["ratio1"])),fmt(1/float(q["ratio2"])),
                         fmt(1/float(q["upper"]))))
    b.add("changes","replica","两个新项目提供了哪些反例？",f"""
    **F　另找仓库，保留阴性结果。** 在前几组筛查后，从 flash-linear-attention 和 bitsandbytes 的文件历史中选出 10 个标题符合条件的改动。按前向可比性和 A100 支持情况保留 3 个，测量前固定各 13 项。两项 FLA 共享项目历史。全部 39 项均满足相应数值标准，逐值相同的数量另列。

    {tab("改动|开发 ×|有效|精确|确认快|确认慢|两轮点估计 ×",stats)}

    {link("FLA",368)} 的 L2Norm 在 262144 × 128 的 BF16 探针上持平，另两项确认加速。{link("FLA",371)} 参考单元测试，使用 1024 × 512、4 组 FP32，未达 1.10×。改为仅一行，两轮耗时比为 1.22 和 1.00，未确认回归。两项均不进入放行分母。

    ### 同一反量化改动的收益有多大

    {tab("输入 · 默认 NF4、块长 64、输出 FP16|确认一 ×|确认二 ×|较保守下界 ×",settings)}

    {link("bnb",1746)} 用合并前后完整库的 CUDA 入口。默认均匀随机字节，使用未压缩的 FP32 缩放系数。采用公开压力图所示的五个矩阵尺寸，其他参数是复现实验的选择。上表列出 8 个输入，下界取两轮加速区间下端的较小者。

    **结果。** 单一最大方阵放行。若把前五个方阵合为门槛，几何平均 {fmt(gate["gain"],3)}×，剩余 8 项也无确认回归。13 项均有加速证据。这里没有可供比较检测策略的阳性样本。
    ""","REPLICATION.md REPLICATION_INPUTS.md replication.csv replication/prs replication/gates replication/pairs",kind="dense")
