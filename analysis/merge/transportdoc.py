"""Match each case across the released and committed implementations."""
from book import fmt,one,rows,tab,yes,link

NAME={"6818":"TRT","1112":"Liger","2752":"FI","13321":"vLLM","16828":"vLLM","20331":"vLLM"}
ANCHORS={("6818",0):"8、3、2",("6818",1):"8、8、2",("6818",6):"128、72、6",
         ("2752",9):"99 × 32K，0.5",("1112",8):"16 × 48 × 8192",("13321",0):"1 × 128 × 128",
         ("16828",5):"16 头，D128，页 16",("16828",6):"8 头，D128，页 32",
         ("16828",7):"16 头，D256，页 32",("16828",8):"8 头，窗口 256",
         ("20331",8):"4096 × 1024"}


def matched(b):
    original=rows("transport_cases")
    assert len(original)==sum(yes(z,"valid") and yes(z,"stable") for z in original)==71
    signals=[x for x in original if yes(x,"signal")]
    assert len(signals)==11 and all(yes(x,"task_loss") for x in signals)
    assert sum(yes(x,"both_loss") for x in signals)==sum(yes(x,"git_loss") for x in original)==8
    assert sum(yes(x,"origins_equal") for x in original)==53 and all(yes(x,"before_exact") for x in original)
    assert sum(yes(x,"task_loss") for x in original)==12
    prs=rows("transport_prs")
    assert len(prs)==6 and all(yes(r,"task_admit") and yes(r,"git_admit") for r in prs)
    assert sum(yes(r,"joint_path") for r in prs)==3
    detail=[]
    for r in prs:
        p=r["pr"]
        detail.append((link(NAME[p],p),r["n"],r["exact"],fmt(1/float(r["task"])),
                       fmt(1/float(r["git"])),r["signals"],r["selected_task_loss"],r["selected_git_loss"]))
    b.add("changes","transport","公开提取版的回归，换回 Git 源码还在吗？",f"""
    对 A 中原先确认回归的 **全部 6 个 PR**，取每次合并的第一父提交和合并提交。直接调用历史算子，保留公开任务的生成器和所有 71 个输入。每个计时块用同一份数据的独立副本，交错测试提取版前后、Git 版前后和重复的 Git 旧端。三轮各 31 块，计时阶段前 10 块核对五种输出关系。

    {tab("PR|输入|同值|提取 ×|Git ×|原回归|提取重放|Git 重放",detail)}

    倍数为本次配对实验的开发输入加速，六项在两种源码上均放行。末两列只数在**原来同一个输入**上仍回归的项。71 项都通过指定检查器和旧端 A/A 稳定性检验。提取重放复现 11/11，Git 复现 **8/11，涉及 5/6 个 PR**。其他输入中，提取版另有 #6818 一项越线，Git 版没有新增回归。

    ### “同值”条件加严后还有哪些证据

    每个版本按来源比较，要求每次都记录最大绝对误差为零。父版本 71 项全部满足，合并版有 53 项满足。#2752 的回归输入不满足，#13321 的开发输入不满足。若开发与回归输入同时要求跨来源逐值相同，#1112、#16828、#20331 三项仍保留链条。不同于按各自数值容差的主结果。

    **推断范围。** 只选已观察到回归的改动，不能估计提取版的漏检率。保留相同种子和顺序便于配对，也限制了新数据上的推断。#13321 固定公开任务的启动参数，#16828 在此只测读取。#6818 使用定义 NDEBUG 的发布式构建。上述比较均限于单次算子调用。
    ""","TRANSPORT.md transport.py transport_prs transport_cases transport_runs",kind="dense")

    detail=[]
    for x in signals:
        p=x["pr"]
        y=one("transport_bounds",pr=p,index=x["index"])
        detail.append((p,ANCHORS[p,int(x["index"])],fmt(x["task"],3),fmt(x["git"],3),
                       fmt(x["git_lo"],3),y["git_least"],fmt(y["transfer_lo"],3)+" – "+fmt(y["transfer_hi"],3)))
    bounds=rows("transport_bounds")
    assert sum(yes(x,"replicated") for x in bounds)==8
    assert all(yes(x,"task_pass") and yes(x,"git_pass") for x in bounds if yes(x,"dev"))
    assert sum(yes(x,"close") for x in bounds)==41 and sum(yes(x,"away") for x in bounds)==12
    assert sum(yes(x,"close") for x in bounds if yes(x,"signal"))==6
    b.add("changes","transfer-code","同一输入的方向和幅度能同时复现吗？",f"""
    下面是原来的 11 项。耗时比 r 是两轮配对中位数的平均，Git 下界取两次常规 95% 区间下端的较小值。越线数为 31 对中 Git 耗时增加超过 20% 的数量，取两轮较少者。末列给出 **Git r / 提取 r** 的保守范围，直接逐块相除。

    {tab("PR|输入摘要|提取 r|Git r|Git 下界|越线数|相对效果范围",detail,"llrrrrr")}

    路由改动 #6818 的三个数为 token 数、专家数、每个 token 选择数。#16828 均为解码，页为每页 token 数。原始输入、精度和参数可按 PR 及下面的数据索引复核。

    **检验门槛的稳健性。** 追加事后检验。每项、每轮对两种 r 和它们的比值各作双侧区间，0.05 分配给 71 × 3 × 3 × 2 个尾部。取第 5 和第 27 顺位。要求开发输入上界低于 1/1.10，两轮回归下界高于 1.20。仍有 6 项两侧放行，8 项输入在两侧都回归。若同一进程内连续计时相关，名义覆盖率不保证成立。

    **幅度要求更高。** 末列取两轮顺位区间的总包络。8 个保留方向的输入中，6 个包络完全落入 1/1.05 至 1.05。扩展到 71 项，有 41 项在带内、18 项未定。其余 12 项明确偏离，全部属于 #6818。后文用独立构建和同步对照解释这项差异。
    ""","TRANSFER_CHECK.md transport_bounds.py transport_bounds transport_bound_runs transport_cases",kind="dense")
