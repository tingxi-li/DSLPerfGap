"""Chinese synthesis. Use the measured panels and check the denominators."""
from argparse import ArgumentParser
from math import log
from pathlib import Path
from book import Book, ROOT, fmt, pct, one, rows, figure, tab, yes, link
from figures import Canvas, INK, RUST, TEAL, GREY, GBG, RBG, LINE, pos
from typeset import render
import neighborsdoc
import clockdoc
import publisheddoc
import consumerdoc
import listdoc
import unitdoc
import tripletsdoc
import lightdoc

MD = ROOT/"analysis/merge_digest_zh.md"
PDF = ROOT/"work/merge-digest.pdf"
WIDTHS = (104903, 133725, 136480)
KS = (1, 8, 32, 256, 5000)


def rank_plot():
    """Do not interpolate between k values. Each row has a fixed permutation within process."""
    c = Canvas("digest-topk", "三个公开向量长度下，改变返回的元素数，比较合并前后的 TopK", 260)
    c.text(5, 16, "返回数 k", 15, INK, 700)
    c.text(106, 16, "新耗时 / 旧耗时　·　对数轴", 15, GREY)
    c.mid(607, 16, "向量长度", 15, INK, 700)
    x = pos(.03, 5, 106, 439, log)
    c.rect(106, 30, x(1/1.10)-106, 197, GBG)
    c.rect(x(1.20), 30, 439-x(1.20), 197, RBG)
    c.xaxis(x, [.04,.1,.25,.5,1,2,4], 30, 227, 1, size=14)
    c.line(x(1.2), 30, x(1.2), 227, RUST, 1, "3 4")
    for j,n in enumerate(WIDTHS):
        c.end(561+104*j, 43, f"{n:,}", 15, GREY, 700)
    for i,k in enumerate(KS):
        y = 57+i*38
        c.end(70, y+5, f"{k:,}", 17, INK, 700)
        if i:
            c.line(3, y-19, 773, y-19, LINE, .7)
        for j,n in enumerate(WIDTHS):
            r = one("pd_rank_cases", comparison="original", phase="cold", n=n, k=k)
            assert yes(r,"valid") and yes(r,"stable")
            assert r["strict"]==("slower" if k<=32 else "faster" if k==5000 else "unresolved")
            color,shape = {"slower":(RUST,"diamond"),"faster":(TEAL,"circle"),
                           "unresolved":(GREY,"square")}[r["strict"]]
            yy = y+(j-1)*10
            c.line(x(r["lower"]), yy, x(r["upper"]), yy, color, 2)
            c.point(x(r["ratio"]), yy, color, 3.9, shape)
            c.end(561+104*j, y+5, fmt(r["ratio"], 3), 17, color, 700)
    return c.finish()


def opening(b):
    f = one("fw_published_panels", pr=40941)
    e = one("framework_changes", phase="graph", pr=40941)
    assert yes(f,"strict") and (e["harmful_inputs"], e["n_held"], e["gains"])==("2","16","6")
    a,z = (one("pd_rank_cases",comparison="original",phase="cold",n=WIDTHS[0],k=k) for k in (1,5000))
    t,u = (one("warper_effects", model="tiny", context="decode", k=k, arm="new", base="old",
               pr=40941) for k in (1,256))
    assert (t["model_all_label"], u["model_all_label"])==("loss","gain")
    b.add("start","opening","公开样例的加速比都超过 22 倍，可以合并吗？", f"""
    [Paddle #40941]({f["url"]}) 优化了 TopK。作者测了三个长度，每次都取最大的 5,000 个元素。公开加速的几何平均为 {fmt(f["shown_speed"])} 倍。在 A100 上重放这三项，首轮图回放为 {fmt(f["speed0"])} 倍。**再测 16 个留出输入，2 个确认变慢，6 个确认变快。**

    {figure(rank_plot(),"控制实验使用原 PR 的父版和合并版。每行三点按右侧长度顺序自上而下排列。橙色为确认回归，绿色为确认加速，灰色为未定。横线为同时界限。")}

    **只改 k。** 在每个长度固定同一组打乱顺序的 FP32 数。以 104,903 为例，取 5,000 个时耗时从 {fmt(float(z["old_us"])/1000,2)} 降至 {fmt(float(z["new_us"])/1000,2)} ms。取 1 个时却从 {fmt(a["old_us"],1)} 升至 {fmt(a["new_us"],1)} µs。三种长度都出现反转。图中每次计时前都写过 256 MiB，各进程测 31 个随机排序块。

    **把同一改动接到模型。** 将历史实现接入 TinyLlama 1.1B，替换下一词过滤器中唯一的 TopK。已有 511 个缓存位置时，单步完整前向到过滤输出，k 为 1 时慢 {fmt(t["model_pct"])}%，为 256 时快 {fmt(-float(u["model_pct"]))}%。固定 k 核对结果后比较两版。改变 k 会影响生成语义。这里检验影响能否传到真实权重的模型，未评估在线服务。
    """, "fw_published_panels framework_changes PD_RANK.md pd_rank_cases WARPER.md warper_effects", kind="cover")


def changes(b):
    main = rows("change_index")
    late = [r for r in main if r["frame"] in set("IJKLM")]
    fw = one("framework_summary", phase="graph", gate="dev", subset="all", selection="primary")
    def counts(data):
        return [len(data)]+[sum(r[key]=="1" for r in data) for key in ("eligible","admitted","confirmed")]
    assert counts(main)==[174,164,125,18] and counts(late)==[52,50,39,10]
    assert sum(int(r["held"]) for r in main if yes(r,"admitted"))==1533
    paired = [r for r in late if r["public_admitted"]==r["public_reported_pass"]=="1"]
    assert len(paired)==9 and {r["pr"] for r in paired if r["public_confirmed"]=="1"}=={"11053","46170","122970"}
    strict = rows("fw_published_panels", strict=1)
    assert len(strict)==6 and {r["pr"] for r in strict if yes(r,"harm")}=={"38602","40941","78409"}
    data = [("主样本 · 14 个仓库",*counts(main)), ("其中的后续样本",*counts(late)),
            ("另测 OneFlow 与 Paddle",*[fw[k] for k in ("attempts","complete","primary","harm")])]
    b.add("changes","changes","通过开发测试的改动里，有多少出现回归？", f"""
    **以一次上游改动为单位。** 原试点 32 项中，17 项按统一协议重测，15 项列明排除原因。重测后仍有 GroupNorm 和 Paged Attention 两例。扩样后，主样本有 **18 项**在其他输入上回归，涉及 9 个仓库。每项也都在另一个留出输入上确认加速。

    {tab("范围|落地改动|可比|放行|确认回归",data)}

    表中第二行包含在第一行内，最后一行单列。我们按统一规则模拟合并前的筛查。指定开发输入或整组样例通过数值检查、加速达到 1.10 倍才放行。部分输入由研究者指定，不能据此推断原项目运行过同一性能测试。

    ### 换成开发者自己报告过的数字呢？

    后续样本中有 9 项，公开数据和本机复测都满足几何平均加速至少 1.10 倍，且单项增时不超过 20%。其中 **3 项**在额外输入上回归，分别是 {link("ort",11053,"ONNX Runtime #11053")} 的 Tile、[PyTorch #46170](https://github.com/pytorch/pytorch/pull/46170) 的 GroupNorm 和 [#122970](https://github.com/pytorch/pytorch/pull/122970) 的 Softmax。

    两个新框架中按相同规则有 8 项放行、5 项回归。再要求公开与本机的**每一个**配对样例都加速至少 1.10 倍，仍有 6 项放行、3 项回归，包括首页的 TopK。

    ### 确认标准有多严格？

    主样本在 1,533 个留出输入中确认了 38 个回归。两次独立复测进程中，配对自助法 95% 区间的下界都必须超过新旧耗时比 1.20。再要求多花 2 µs，仍涉及 18 项改动。对计划输入做同时校正，保留 17 项。若另行剔除公开提取样本和原试点的六个仓库，60 项放行中仍有 12 项回归。选样有针对性，不能将这些比例外推到开源社区。
    """, "change_index workload_index PILOT_OVERLAP.md SIMULTANEOUS.md pilot_exclusions framework_summary fw_published_panels", kind="dense")


def controls(b):
    from kvdoc import mixed_case
    g = []
    for k in (2048,2049,4096,4097):
        def read(arm):
            return one("group_factorial",per_group=4,prep="evict",length=k,arm=arm,baseline="old")
        r = read("new")
        g.append((f"{k:,}",f"{int(r['block']):,}",fmt(r["old_us"],1),fmt(r["new_us"],1),
                  fmt(read("new_small")["new_us"],1),fmt(read("both")["new_us"],1)))
    a,d = mixed_case(1,16),mixed_case(1,16,1)
    reverse,restore = mixed_case(1,16,arm="value"),mixed_case(1,16,arm="hybrid")
    q = one("later_grid_summary",view="primary",method="ordinary",pr="all")
    assert (q["one_gain"],q["one_gain_prs"],q["losses"])==("14","7","22")
    ix = rows("index_effect",pr=1046)+rows("index_effect",pr=4579)
    assert len(ix)==168 and not any(yes(r,"both_x10") for r in ix)
    assert sum(1/1.1<=float(r["both_lo"])<=float(r["both_hi"])<=1.1 for r in ix)==137
    b.add("mechanism","mechanism","同一项改动，改哪个参数就会反转？",f"""
    在后续样本的 10 项回归上，先复现 22 对快慢输入，再测试其余参数组合。**其中 14 个慢输入只需改一个记录的参数就能确认加速，分布在 7 项改动中。** 输入对共享 PR，不能按 22 个独立样本计算。

    ### GroupNorm　只多一个位置，能靠换回小分块恢复吗？

    {link("Liger",1112)} 每组 4 个通道。长度加一，每组多四个元素。表内以 µs 计，每行保持输入不变，分别把合并版的分块换成边界前的大小，或让编译器在编译时获知每组大小与通道数。编译器版本固定，计时排除编译。

    {tab("长度|合并版分块|旧版|合并版|小分块|尺寸特化",g)}

    在 2,049 处，缩小分块能收回大部分损失。在 4,097 处，同样操作后仍需 429.1 µs，尺寸特化才把耗时降到 32.8 µs。两次跨过分块边界，干预效果不同。

    ### Paged Attention　多一个查询词元就走另一条路径

    {link("vLLM",16828)} 固定 16 个查询头和三条请求的最终长度 523、37、2,011。最后一条请求的查询从 1 个词元变成 2 个，旧版开始执行预填工作，缓存写入加读取的新旧耗时比从 **{fmt(a["ratio"],3)} 降至 {fmt(d["ratio"],3)}**。

    在 1 个词元时，只给旧版换上新版 V 布局，比值为 {fmt(reverse["ratio"],3)}。只给合并版恢复旧布局，比值为 {fmt(restore["ratio"],3)}。分母均为旧版。这个干预定位到布局，不能据耗时推断缓存命中率。96 项 BF16 比较都满足相对 L2 误差不超过 0.005，收紧到 0.002 则全部排除。

    ### Embedding　改变重复索引并未确认相同幅度的变化

    两项索引改动中，168 次分布对照都未确认新旧耗时比改变超过 1.10 倍。137 个区间落在 1/1.10 至 1.10 内，另 31 个未定。绝对耗时仍可能随索引改变。
    ""","later_grid_summary group_factorial kv_mixed_summary kv_mixed_checks index_effect",kind="dense")


def impact(b):
    import findings
    settings = []
    for title,pr,extra in (("SwiGLU · 解码",29512,dict(study="lm_scope",path="decode",batch=1)),
                           ("注意力 · 查询 1 个",16828,dict(study="kv_history",length=2048,chunk=1)),
                           ("注意力 · 查询 2 个",16828,dict(study="kv_history",length=2048,chunk=2))):
        r = one("transfer_settings",pr=pr,model="q25_3",**extra)
        settings.append((title,link("vLLM",pr,"#"+str(pr)),*(pct(r[k+"_ratio"]) for k in ("local","one","full"))))
    assert [len(rows("model_settings",panel=p,status="eligible")) for p in ("first","later")]==[211,255]
    assert findings.prefixes()=="en-prefix"
    b.add("models","models","从调用一次到全网替换，整模多花多少时间？",f"""
    两批选定的模型实验分别覆盖 12 和 8 项改动，227 个设置中 211 个、314 个中 255 个可比。按同一设置下的整模旧版耗时计算变化，确认增减要求超过 ±1% 的界限。区间跨界时保留未定。

    ### 稀释和累积　Qwen2.5-3B，批量 1，FP16

    {tab("算子|vLLM|单次算子|替换一处|全部 36 处",settings)}

    **稀释。** SwiGLU 使用公开提取实现，缓存 128 个词元。第 19 层单测省下约 36%，但只换这一处时，整模点估计接近零。换完 36 处才节约约 2%。

    **累积。** 注意力采用 Git 历史代码，最终长度固定在 2,048。一个查询词元时，单处替换的整模区间为 +0.87% 至 +1.34%，未能确认超过 1%。全部替换后慢 47.22%。两个查询词元时，全换快 81.73%。分母始终是相同工作负载的旧版。

    ### 反转　ResNet-50 GN，按执行顺序逐处换入 GroupNorm

    {figure("en-prefix","Liger #1112 历史代码，CUDA 图。横轴为已替换的调用数，纵轴为整模耗时变化。色带为 ±1%。橙色为确认变慢，绿色为确认变快。")}

    只换第一处慢 2.85%，全换快 21.28%。前 11 处首次确认加速，到 12 处又回到 ±1% 内，从 15 处起才一直确认加速。同步即时执行下没有确认同样的反转。两批模型实验中，仅这一项改动确认单处与全换方向相反。
    ""","transfer_settings model_settings gn_prefix_curves gn_prefix_estimates model_reversals",kind="dense")


def batches(b):
    from biasdoc import batch_plot
    batch_plot(Book())
    b.add("models","batches","查表的输入和次数都相同，为什么整模结论不同？",f"""
    [Paddle #72225](https://github.com/PaddlePaddle/Paddle/pull/72225) 改动了按索引取行的方式。把父版和合并版分别接到 14 个有真实权重的分类器，替换所有相对位置偏置查表。用 FP16 和 FP32 各测批量 1 和 16，共 56 个设置。

    **确认慢逾 1% 的 11 个设置都在批量 1。** 将同一张图片放到 16 张图片的首位，查表的内容、形状、索引、调用顺序与次数都不变。10 组的整模差异回到 ±1% 内，剩下一组未定。

    {figure("gather-batches","仅展示批量 1 确认变慢的 11 组。右侧为同一模型与精度下两种批量的整模增时。横线覆盖两次复测与两份旧版对照的区间。")}

    **绝对增时与占比要一起看。** Swin S 半精度分别增加 82.9 和 87.0 µs，占比却从 3.08% 降到 0.91%。逐对比较绝对增时，9 组的差值区间跨零，另两组一高一低。

    如果一条规则只看到查表本身、每个位置及调用次数，两种批量的判定就会相同。在上述 10 对里每对至少会错一次。把整模门槛提高到 2% 和 5%，这样的冲突只剩 4 对和 0 对。这里研究一项改动对部署条件的敏感性。
    ""","BIAS_BATCH.md bias_batch_pairs bias_batch_contrasts bias_full_summary bias_full_requests",kind="dense")


def cost(b):
    from deploymentbudgetdoc import view
    table = []
    for key,label in (("uniform","均匀随机"),("minimum","最小优先"),("maximum","最大优先"),
                      ("extremes","两端交替"),("boundary","边界优先"),("path","路径优先")):
        def q(k):
            return one("frontier_decisions",target="relative",policy=key,subset="review",budget=k)
        r = q(2)
        assert (r["n"],r["harm"])==("39","10")
        table.append((label,*(fmt(q(k)["located"]) for k in (1,2,5)),fmt(r["false"]),fmt(r["seconds"],1)))
    for key,hits,limited in (("observed",6,2),("extremes",5,5)):
        assert float(one("framework_policies",phase="graph",subset="all",policy=key,budget=2)["located"])==hits
        assert float(one("fw_budget_limits",panel="locked",policy=key,limit="0.1")["located"])==limited
    assert [(fmt(view("later",p)["covered"]),fmt(view("later",p)["located"])) for p in ("extremes","frequency")]==[
        ("3.50","1.50"),("1.07","1.07")]
    b.add("testing","budget","最多再测两个输入，该把预算花在哪？",f"""
    先看主样本后续收集的 39 项放行改动。每项另备 16 个输入，其中 10 项改动有确认回归。按指定顺序测试，首次报警就停。**报警的那个输入必须经两轮确认，才算定位到该项回归。**

    {tab("策略|补测 1 项|2 项|5 项|2 项时误拦|2 项时总秒数",table)}

    前三列为预计定位的改动数，满分 10。误拦是对本组 16 个输入未确认回归的改动报警。秒数是全部 39 项的首轮筛查开销。随机为无放回抽取的精确期望。边界指分块或整除边界，路径优先试另一语义分支。

    ### 计入准备时间，排序会改变

    在 OneFlow 和 Paddle 中另做比较。22 项放行改动有 8 项回归。基于实际启动分组，在每项顶多补测两次时能定位 **6 项**，按大小两端交替能定位 **5 项**。若每个 PR 只给 100 ms 且计入图捕获，前者降至 **2 项**，后者仍有 **5 项**。不同项目和预算下没有一致的优胜者。

    ### 选到了出问题的部署，算子测试也可能不报警

    在后组通过开发门槛又测过模型的 7 项改动里，4 项有整模回归。回放每项选两个部署的决策，按局部工作量两端交替，预计能覆盖 3.50 项。若还要求该部署的一次局部调用慢逾 20%，就只能定位 1.50 项。相同部署改测整模，按增时 1% 报警，能定位 3.50 项。优先选调用次数最多的部署，局部测试只定位 1.07 项。

    这些比较用已记录的部署和计时回放决策。部署数相同，整模与局部测量的成本不同。路径、边界和调用位置值得覆盖，现有证据还不足以把某一种排序当作通用方法。
    ""","FRONTIER.md frontier_decisions FW_BUDGETS.md framework_policies fw_budget_limits DEPLOYMENT_BUDGET.md deployment_budget_summary",kind="dense")


def decisions(b):
    case = one("augment_panels", pr=11053)
    total = one("augment_sum_panels", pr=11053)
    additions = rows("add_one_examples",rule="simultaneous")
    assert len(additions)==1 and len(rows("augment_sum_panels",sample="framework",strict_both=1))==4
    a = additions[0]
    assert (a["pr"],a["signal_ids"],a["before_ids"],a["added"])==("46170","13","12|13|16","2")
    b.add("decisions","decisions","测到了回归，汇总成绩仍可能放行",f"""
    **反例一　最慢的输入也没能拉低平均分到门槛以下。** {link("ort",11053,"ONNX Runtime #11053")} 的 18 个公开尺寸在 A100 上都更快，另测的 16 个输入却有 4 个确认回归。把首轮最坏的一项加进原表，其耗时是旧版的 {fmt(case["maximum"])} 倍，19 项的几何平均加速仍达 **{fmt(case["one"],3)} 倍**。换用旧版和新版各行中位耗时之和的比值，降至 {fmt(total["one"],3)} 倍。

    项目在后续的 {link("ort",11187,"#11187")} 报告了客户模型变慢。客户输入没有公开。我们在 T5 解码器打分图中换入同一改动，批量为 4，长度依次取 1,023、1,024、1,025，整图增时依次为 0.188%、1.613%、0.162%。

    **反例二　一个已被平均分拦下的改动，再加一项就放行。** 对 [PyTorch #46170](https://github.com/pytorch/pytorch/pull/46170) 保留公开输入，加入第 12、13、16 项补测。第 13 项确认回归。再加第 2 项，不删除任何计时。

    {tab("补测编号|首轮几何平均加速|确认轮同时界限|仅看平均值",
       [("12、13、16",fmt(a["before"],4)+"×","上界 "+fmt(a["before_limit"],4)+"×","拦下"),
        ("12、13、16、2",fmt(a["after"],4)+"×","下界 "+fmt(a["after_limit"],4)+"×","放行")])}

    这是枚举子集后的存在性反例。在两个框架的 5 项公开与本机达标却回归的改动中，4 项的 65,535 种非空补测子集，无论按几何平均或总耗时计分，加入原表后都还达标。**选对输入和保留单项判定缺一不可。**

    ### 给维护者的合并检查

    1. 记录目标工作负载、真实执行路径和准备开销。先补测改动涉及的边界两侧与不同分支。
    2. 保留每个输入的新旧耗时与绝对差。复测同一报警输入，再决定是否针对这类输入保留旧实现。
    3. 在目标模型比较原版、替换一处和按部署方案全换。根据实际服务可接受的幅度决定是否合并。

    A100-SXM4-40GB，SM 1,215 MHz。驱动 580.105.08，PyTorch 2.8.0+cu126，Triton 3.4.0，NVCC 12.8.93。固定环境，仅测前向，未用硬件计数器。GH200 和 RTX 6000 Ada 留待复测。
    ""","augment_panels augment_sum_panels ADD_ONE.md add_one_examples zoo_transport DEVICES.md",kind="dense")


def compile_book():
    b = Book()
    ledger=consumerdoc.coverage if consumerdoc.ready() else publisheddoc.chain
    for part in (opening,changes,neighborsdoc.focus,controls,unitdoc.control,listdoc.focus,lightdoc.matched,
                 impact,batches,ledger,consumerdoc.opportunities,publisheddoc.layout,clockdoc.matched,
                 cost,neighborsdoc.real,tripletsdoc.matched,tripletsdoc.compare,decisions):
        part(b)
    return b


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--preview",type=Path)
    p.add_argument("--markdown",action="store_true")
    a=p.parse_args()
    paper=compile_book()
    paper.save(a.preview/MD.name if a.preview else MD)
    if not a.markdown:
        render(paper,a.preview/PDF.name if a.preview else PDF,proof=a.preview)
