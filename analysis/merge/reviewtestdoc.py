"""Evidence from benchmark source and correctness suites, separate from the PR gate."""
from statistics import median

from book import EXP, TABLES, fmt, link, load, one, pct, rows, tab, yes

SGL = (("new", "单遍 Triton"), ("fi", "FlashInfer"), ("torch", "PyTorch"), ("old", "改动前"))
WIDTHS = (32, 64, 128)


def trace(b):
    calls = load(EXP/"binding_callbacks.csv")
    ranges = load(EXP/"binding_ranges.csv")
    study = one("change_index", frame="A", pr=17305)
    relevant = one("binding_counts", item="loop_lambda_pairs")
    assert relevant["urls"] == "1"
    grouped = []
    for width in WIDTHS:
        cs = [v for v in calls if int(v["width"]) == width]
        orig, fixed = [[v for v in cs if int(v["bound"]) == d] for d in (0, 1)]
        assert len(orig) == len(fixed) == 27
        assert {v["actual"] for v in orig} == {"262144"}
        assert all(v["actual"] == v["label"] for v in fixed)
        distortions = [float(v["published_max_over_min"]) for v in ranges if int(v["width"]) == width]
        assert len(distortions) == 3
        grouped.append((width, len({v["label"] for v in cs}), len({v["actual"] for v in orig}),
                        sum(v["actual"] != v["label"] for v in orig), len({v["actual"] for v in fixed}),
                        fmt(max(distortions), 5)))
    assert study["losses"] == "0" and int(study["held"]) == 8
    b.add("changes","callback-trace","表里列出 27 个形状，计时器实际见到几个？",f"""
    {link("SGL",17305,"SGLang #17305")} 提出单遍 RMSNorm。正文列出 3 个头宽，每个头宽有 9 个序列长度，从 1,024 到 262,144。每个尺寸计时三个实现。最大和最小长度相差 256 倍，同一实现的公开耗时却几乎相同。

    ### 只记录回调收到的形状

    保留正文代码的两层循环、计时位置和回调调度，把建张量和计时的部分换成形状记录器。预热在内层循环中立即执行，能遍历每个张量。计时器在循环结束后调用保存的函数，这时它们都读取最后一个张量。让函数在创建时记住输入，再记录一次。

    {tab("头宽|标签数|实测长度数|标签不符 / 27|改后长度数|表中最大比",grouped)}

    每行 27 次调用，末列是三个实现各自公开耗时最大值与最小值的比值，取其中最大者。81 个计时回调有 **72 个实际形状与标签不同**。改为创建时绑定后，27 个不同形状都到达计时器。独立最小实现复核了每次调用。

    ### 证据能说明什么

    对 A–F 的 122 份正文作事后语法筛查。{one("binding_counts",item="fences")["urls"]} 份有代码围栏，{one("binding_counts",item="parsed")["urls"]} 份含可解析片段，{one("binding_counts",item="calls")["urls"]} 份含调用。只有这一份触发了在循环内捕获循环变量的规则。它只能提示复核，无法据此估计此类问题发生率。

    **主实验独立计数。** A 组按自己的输入生成器测到开发加速 {fmt(study["speed0"])}×，8 个留出输入均未确认回归。这里重放的是公开文本，无法还原合并时实际运行的脚本，也没有根据这项发现改变该 PR 的放行结论。
    ""","BINDING.md binding_trace.py binding_callbacks.csv binding_ranges.csv binding_counts binding_scan.csv change_index")
    if (TABLES/"binding_cells.csv").exists():
        binding(b)


def binding(b):
    tests = rows("binding_timer")
    assert len(tests) == 324
    items = []
    for w in WIDTHS:
        for k, name in SGL:
            t = one("binding_summary", width=w, arm=k)
            values = [fmt(t[f], 2) for f in ("late_span", "bound_span", "smallest_late_us", "smallest_bound_us", "inflation")]
            items.append((w, name, *(values if yes(t,"valid") else ("排除",)*5)))
    costs = []
    for prep, label in (("evict","冲刷"),("repeat","重复")):
        for arm, base, title in (("new","old","新 / 旧"), ("new","fi","新 / FI"), ("aa","old","旧 / 旧")):
            cells = rows("binding_cells", prep=prep, arm=arm, base=base)
            assert len(cells) == 27
            valid = [t for t in cells if yes(t,"valid")]
            ranked = [float(t["ratio"]) for t in valid]
            costs.append((label,title,len(valid),sum(yes(t,"gain") for t in valid),
                          sum(yes(t,"loss") for t in valid),fmt(min(ranked),3) if ranked else "—",
                          fmt(max(ranked),3) if ranked else "—"))
    b.add("changes","callback-cost","绑定输入后，RMSNorm 曲线改变了多少？",f"""
    用相同 BF16 张量、权重及 Triton 图计时器，随机安排原脚本和创建时绑定输入的调度，记录三轮计时。前三个实现对应原表，另加 SGLang 旧版作为第四个历史对照。每个头宽的头数为 40。

    {tab("头宽|实现|原跨度|绑定跨度|原 µs|绑定 µs|放大倍数",items,"rlrrrrr")}

    跨度为九个长度下三轮中位耗时的最大值除以最小值。时间列看最小标签 1,024。放大倍数先在各轮取原调度除以绑定调度，再对三轮取中位数。

    ### 换回实际输入，重新作前后比较

    {tab("准备|比较|有效 / 27|确认快|确认慢|最小比|最大比",costs,"llrrrrr")}

    每个实际形状再做 31 块配对计时，末两列取两轮复测中位比均值的范围。快和慢分别要求两轮区间都支持加速至少 1.10× 或慢超 20%。FI 即公开基准中的 FlashInfer，和 SGLang 的历史旧版分列。旧 / 旧为计时对照。
    ""","BINDING.md binding_summary binding_timer binding_cells binding_paired results/binding_build.csv",kind="dense")

def totals(xs, field):
    return sum(yes(t,field) for t in xs)


def rate(t, key="ratio", digits=2):
    if not yes(t, "valid"):
        return "排除"
    suffix = "↑" if yes(t,"harm") else "↓" if yes(t,"gain") else ""
    return fmt(t[key], digits)+suffix


def top_p(b):
    if not (TABLES/"air_test_cells.csv").exists():
        return
    cells = rows("air_test_cells")
    unit = [x for x in cells if x["phase"] == "unit"]
    assert len(unit) == 36 and len(cells) == 68
    sets = []
    for v in sorted({int(t["v"]) for t in unit}):
        for end in (False, True):
            these = [x for x in unit if int(x["v"]) == v and (float(x["p"]) == 1.) == end]
            if not these:
                continue
            sets.append((v, "= 1" if end else "< 1", len(these),
                         *(totals(these,k) for k in ("both_assert","valid","gain","harm","harm_aa"))))
    focus, = [t for t in unit if int(t["v"]) == 32000 and int(t["b"]) == 99 and float(t["p"]) == .5]
    tests = []
    for label,dist in (("均匀","uniform"),("正态","normal")):
        for fixed in (1, 0):
            for ph,title in (("graph","图"),("direct","直接")):
                condition = [t for t in cells if t["phase"] == ph and t["distribution"] == dist and int(yes(t,"fixed")) == fixed]
                assert len(condition) == 4
                def pair(a,b):
                    x, = [t for t in condition if t["baseline"] == a and t["arm"] == b]
                    return rate(x)
                tests.append((label,"42" if fixed else "重采样",title,pair("old","new"),
                    pair("release_old","release_new"),pair("release_old","old"),pair("release_new","new"),
                    "过" if yes(condition[0],"stable_aa") else "未过"))
    b.add("changes","air-test-suite","同为 Top‑P 单测尺寸，换一组概率会改变判断吗？",f"""
    重放 {link("FI",2752,"FlashInfer #2752")} 合并时的单元测试函数体和全部参数，保留其随机种子 42、参考输出和断言。分别调用父提交和合并提交的实现。第一表是各配置的次数。双断言指两版各轮都通过，纳入还需通过捕获结果和独立参考核查。旧版重复对照用于末列。

    {tab("词表|阈值 p|配置|双断言|纳入|确认快|确认慢|慢且对照过",sets)}

    **批量 99、词表 32,000、p = 0.5。** 在原函数体生成的输入上，新旧耗时比为 {rate(focus)}。下表保持此形状，每个计时块让四个实现共用同一概率张量。均匀值归一化或正态值经 softmax。重采样时按计时块和进程更换种子，固定时始终用 42。

    {tab("分布|种子|模式|Git 新旧|提取新旧|旧 G / 提|新 G / 提|对照",tests,"lllrrrrc")}

    G 为 Git。旧、新两列分别比较同一版本的两个来源。数值为两轮复测配对中位比的均值。↑ 和 ↓ 分别要求两轮区间支持慢超 20% 和加速超过 1.10×。对照要求 Git 旧版重复计时各轮差异在 1.05 倍内或低于 2 µs。直接调用时间可包含主机提交造成的等待。保留断言和性能结果，不能从代码存在推断原项目执行过这项测试。
    ""","AIR_TESTS.md AIR_GROUPING.md air_test_cells air_test_runs air_tests.py",kind="dense")


def reductions(b):
    if not (TABLES/"functional_summary.csv").exists():
        return
    all_rows = rows("functional_summary")
    assert sum(int(t["cases"]) for t in all_rows) == 788
    job = {int(t["pr"]):t for t in load(EXP/"functional_jobs.csv")}
    details = []
    for pr in (12859,12858,952):
        g = [t for t in all_rows if int(t["pr"]) == pr and not yes(t,"quick")]
        for v in sorted(g, key=lambda t:(t["entry"], t["prep"])):
            details.append((f"#{pr}",v["entry"],"冲刷" if v["prep"] == "evict" else "重复",
                            *(v[k] for k in ("cases","valid","gain","harm","located","material","strict"))))
    checks = []
    for pr in (12859,12858,952):
        for prep in ("evict","repeat"):
            g = [t for t in all_rows if int(t["pr"]) == pr and t["prep"] == prep]
            sets = [[t for t in g if t["log_mark"] == "1"], [t for t in g if yes(t,"quick")],
                    [t for t in g if not yes(t,"quick")]]
            def line(entries):
                if not entries:
                    return "—"
                return " / ".join(str(sum(int(v[k]) for v in entries)) for k in ("harm","valid","cases"))
            checks.append((f"#{pr}","冲刷" if prep == "evict" else "重复",*(line(s) for s in sets)))
    b.add("changes","flag-test-suite","已通过的归约测试，是否覆盖发生退化的入口？",f"""
    [FlagGems 的 any 作业]({job[12859]["job_url"]}) 与 [all 作业]({job[12858]["job_url"]}) 各记录 24 项通过。根据对应提交重建单轴和全张量的非空输入组合，分别核查形状、类型和数值。另加没有匹配作业的 Argmax，保留低精度并列最大值。按每种调用方式对照历史父版，标为 dim 的入口指定归约轴。

    {tab("改动|入口|准备|配置|有效|快|慢|定位|复核|校正",details,"rllrrrrrrr")}

    快和慢均需两轮确认。定位指慢且首轮同一输入已报警。复核再要求两轮配对中位增量都至少 2 µs，且旧版重复误差在 1.05 倍内或低于 2 µs。校正再对 394 个输入、两种准备和两轮确认分配单侧 5% 尾概率。

    ### 只选日志标记、快速组合或完整组合

    {tab("改动|准备|日志同标记|快速|完整",checks)}

    每格为确认慢 / 有效 / 计划。日志同标记只取完整模式中命名一致的入口。快速和完整按源码重建，在同一张 A100 上独立抽样。未重建原 CI 环境或其当时的随机数。不同的 keepdim 设置可能调用同一核，各格均不能当作新增 PR。
    ""","FUNCTIONAL.md functional_jobs.csv functional_summary functional_cells functional_runs",kind="dense")
