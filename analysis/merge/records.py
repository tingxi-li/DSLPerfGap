"""Check the developer scenario at the level the evidence supports."""
from book import IBM, EXP, fmt, link, one, rows, tab, yes
from figures import affected, NAMES
from changes import path


def records(b):
    news = rows("evidence_counts", arm="A", series="new")
    evidence={x["filter"]:x for x in news}
    selected=(("all","新增改动全部"),("numeric","正文有可比数字"),("numeric_pair","正文有前后两端数值"),
              ("operator_included_pair","含算子对比且有前后数值"),("model_only_pair","仅模型层有前后数值"),
              ("missing_comparator","未识别出可比数值"))
    items=[]
    for k,label in selected:
        v=evidence[k]
        items.append((label,v["prs"],v["admitted"],v["confirmed"],v["confirmed_prs"] or "—"))
    prefix = "https://github.com/"
    b.add("changes","evidence","开发者究竟报告过什么性能证据？",f"""
    如果要求 PR 正文中能看到修改前、后的实际数值，新增样本从 35 个变为 **20 个**，其中 17 个通过本研究的开发输入门槛，**3 个**在其他输入上确认回归。进一步要求正文含算子层对比，只剩 1 个回归。证据标准会改变能写入论文的结论。

    {tab("公开证据的范围|PR|放行|回归|涉及的 PR",items,"lrrrl")}

    表中各行按条件筛选，有重叠。判断只读 PR 正文里能直接识别的前后数据或相对数字。有模型吞吐数字只能证明报告过这类对比。正文可能在合并后编辑，截图、外链或文字描述里还可能有未编码的数据。未识别出数字的 PR 仍可能做过测试。

    ### 案例是否都来自同一处实现

    {link("TRT",7068,"TensorRT‑LLM #7068")} 是 {link("TRT",6818,"#6818")} 的发布分支移植。两个公开任务保留的旧实现不同，主样本沿用原始构造。去掉发布移植后，新样本仍有 **4/29** 确认回归。同时去掉原 PR、发布移植与相邻的 #4955，仍有 **3/27**。

    另一套从 Git 历史抽取的 FlagGems 样本 B 中，13 个 PR 正文出现可比数值。10 个可完整测试且放行，**0 个**确认回归。两例 B 组回归都来自未识别出可比正文数字的样本，适合检验机制，不能证明原作者已经测出加速。

    > **写作边界**　正文中有可比数字、作者报告了加速、项目强制执行性能门槛，分别需要更强的证据。所有主结果均保留开发输入的选择来源。
    ""","EVIDENCE.md claims.csv evidence evidence_counts changes")

    panels=rows("panels",comparable=1)
    joint = [x for x in panels if all(yes(x,k) for k in ("panel_admit","trial0_admit","trial1_admit","trial2_admit"))]
    hold = [r for r in joint if int(r["outside"])]
    assert len(panels)==13 and sum(int(r["panel_n"]) for r in panels)==378
    assert len(joint)==9 and len(hold)==7 and sum(int(r["confirmed_outside"]) for r in hold)==1
    data=[]
    for r in panels:
        repo = {"vllm-project":"vLLM","flashinfer-ai":"FI","sgl-project":"SGL"}[r["url"].split("/")[3]]
        data.append((link(repo,r["pr"]),r["panel_n"],fmt(r["panel_gain"],3),
                     r["overlap"],fmt(r["trial0_gain"],3),
                     ("通过" if r in joint else "未过"),r["outside"]))
    b.add("changes","panels","用公开表格的整组输入当作门槛",f"""
    35 个新增 PR 中有 15 个能匹配到性能表尺寸，13 个能进一步提取前后实测值，共 378 行。每组要求几何平均加速 ≥ 1.10× 且每行 r ≤ 1.20。下表的加速列均为倍数。FI 指 FlashInfer，SGL 指 SGLang。

    {tab("PR|原表行|原表加速|匹配数|A100 加速|双边|额外项",data,"lrrrrcr")}

    “原表”使用选定面板的所有行。“A100”是公开任务中尺寸与表格匹配的输入，共 113 项，对应 126 行。有些批量和长度按乘积对应。原表 12 组通过，A100 第 0 轮有 10 组通过。双边要求原表通过且 A100 三轮都通过，共 **9 组**。原始设备、计时边界、数据分布和实现版本可能不同。

    **7 组还留有未匹配输入，其中 1 组确认回归。** {link("FI",2752)} 在 H20 表中加速 19.61×，匹配尺寸的 A100 提取任务为 1.90×。额外的 4 项中有 1 项确认变慢。这个小分母最接近“已公开性能收益，补测仍会发现问题”的场景。

    **只用可匹配行会改变结论。** {link("vLLM",26234)} 在匹配部分的原表加速为 1.426×，全表 56 行中 28 行变慢，整体 1.0976×。判断使用未取整的数字。{link("FI",588)} 和 {link("SGL",17305)} 的比较对象不足以纳入双边对照。
    ""","PANELS.md panel_summary.csv panel_overlap.csv panels repeated_gates",kind="dense")

    snapshot=one("external_summary",frame="released",source="all")
    assert snapshot["same_rows"]=="9" and snapshot["joint_full_harm"]=="0"
    compared=[]
    for r in affected()[:6]:
        k=r["pr"]
        t=one("external_prs",pr=k)
        c=[x for x in rows("external",pr=k,dev=0) if yes(x,"confirmed")]
        compared.append((path(r), "直接" if t["method"]=="direct" else "编译",
                         fmt(t["dev_speedup"]),t["held_flags"],
                         str(sum(yes(x,"flag") for x in c))+" / "+str(len(c)),
                         str(sum(yes(x,"both_flag") for x in c))+" / "+str(len(c))))
    b.add("changes","external","公开归档能否提前提示这些风险",f"""
    [IBM 的 H100 计时记录]({IBM}/src/swe_kernel_bench/entries/flashinfer-ai_flashinfer/2752/e0/results/target.json)覆盖 A 的全部 642 个输入。用同一输入清单检查，A100 上 6 个回归 PR 在归档中都至少有一个**相同的输入**超过 1.20。11 个回归输入中有 9 个对应上，新增样本的 6 个全部对应。

    {tab("PR|旧端|开发加速|额外报警|相同输入|两半均报",compared,"lcrrrr")}

    每端 100 个归档时间，按原记录的上中位数作比，开发加速以倍数表示。末两列的分母都是本地确认的输入数。“两半均报”把每端各分成前后 50 项，两部分都超过门槛。归档只有一次运行，不能把拆半当成独立复测。

    ### 为什么同样的输入能发现问题，开发门槛却不一致

    本地放行的 50 项里，归档有 7 项在其他输入上报警，6 项与本地回归重合。若同时要求两边在开发输入上都加速 1.10×，剩 43 项，本地仍有 3 个确认回归。归档自己的 47 个开发放行项中，3 项在其他输入上报警。

    如果额外要求归档的**完整清单**满足几何平均加速和最差耗时比要求，本地开发门槛与该要求同时放行 39 个，未确认回归。完整清单包含了用于核对的同名输入，这个结果只能说明覆盖已知输入的价值。

    **来源限制。** 归档由 IBM SWE‑KERNEL‑BENCH 贡献者提供，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 派生统计。48 个 PR 采用直接旧端，12 个采用编译旧端。设备、计时协议和基线可能同时改变。H100 行不计入本次实测设备。
    ""","EXTERNAL.md external_timings.csv external_prs external_summary")

    tags=[]
    for r in affected():
        a=one("ship",pr=r["pr"],rule="triple")
        tag=f'[{a["tag"]}]({a["release_url"]})' if a["tag"] else "无候选"
        matched="相同" if a["main_same"]=="1" else ("已变" if a["tag"] else "未知")
        tags.append((path(r),a["merged"][:10],tag,matched,
                     "目标提交较晚" if a["postdated"]=="1" else ("未见倒置" if a["tag"] else "—")))
    b.add("changes","ship","合并的实现后来进入了哪个发布标签",f"""
    对 11 个上游仓库的 931 条发布记录做祖先检查。8 个确认回归的 PR 中，**7 个**的合并提交能在后续稳定标签中找到。事后指定每例一个主要实现文件，**5 个**在对应标签下仍与合并时逐字节相同。

    {tab("改动|合并日期 UTC|首个匹配标签|主文件|时间核对",tags,"llcll")}

    ### 从已合并到用户可见，中间还有两步

    先取合并后公开、非草稿、非预发布、版本号三段的标签，按发布时间查找首个包含合并提交的目标。再对照修改的每一个路径。A 中 58/60 找到合并祖先。去掉标签指向晚于发布日期提交的例子，保留 51 个，42 个开发放行，5 个确认回归。

    {link("TRT",6818)} 到 v1.1.0 时主要文件已改变。另查其发布移植 {link("TRT",7068,"#7068")}，在 [v1.0.0](https://github.com/NVIDIA/TensorRT-LLM/releases/tag/v1.0.0) 留有相同文件。vLLM 的 v0.9.0 当前指向的提交晚于 GitHub 发布时间。无法从现有记录重建原始安装包。

    > 标签记录的是当前能看到的源码。即使一个文件没有变化，依赖、调用条件和构建选项仍可能改变。还需验证服务入口能否调用该实现，再讨论实际影响。
    ""","SHIP.md ship_releases.csv ship ship_paths.csv ship_sensitivity")
