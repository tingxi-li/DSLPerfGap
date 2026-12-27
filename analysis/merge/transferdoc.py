"""Synthesis across prespecified matched positions. Avoid duplicate implementations in the counts."""
from book import fmt, one, rows, tab, yes

NAME={"1112":"GroupNorm","20331":"INT8","8935":"LayerNorm","16828":"注意力",
      "63590":"AWQ","2752":"Top-P","1046":"选行","4579":"索引","26234":"RMSNorm",
      "27931":"RMSNorm","29512":"SwiGLU","4733":"激活 †","5614":"激活"}
V="transfer_views"
S="transfer_summary"


def transitions(level):
    patterns=(("faster","单测加速"),("slower","单测回归"),("other","其余")) if level=="local" else (
         ("faster","单处变快"),("slower","单处变慢"),("inside","单处在带内"),("unresolved","单处未定"))
    entries=[]
    for state,title in patterns:
        items=[one("transfer_transitions",source=level,start=state,span="all",end=end,view="distinct",rule="base")
               for end in ("faster","slower","inside","unresolved")]
        entries.append((title,sum(int(x["settings"]) for x in items),*[
            (r["settings"]+" / "+r["prs"]) if int(r["settings"]) else "—" for r in items]))
    assert sum(t[1] for t in entries)==211
    return entries


def synthesize(b):
    panels=rows(S)
    assert len(panels)==14
    data=[]
    for x in sorted(panels,key=lambda v:(v["pr"]=="4733", v["pr"]=="16828" and v["model_source"]=="extracted",
                              v["frame"],int(v["pr"]))):
        pr=x["pr"]
        a="Git" if x["model_source"]=="git" else "提取"
        title=f'[{pr}]({x["url"]}) · {NAME[pr]}'
        data.append((title,a,fmt(x["development"],3),x["eligible"]+" / "+x["n"],
                     int(x["local_faster"])+int(x["local_slower"]),
                     x["diluted"],x["accumulated"],x["reversed"],x["full_faster"]+" / "+x["full_slower"]))
    all_row=one(V,view="all",rule="base")
    assert [int(all_row[k]) for k in ("total","eligible","unstable","invalid","bypass")]==[281,261,9,3,8]
    assert [int(all_row[k]) for k in ("large","diluted","accumulated","reversed")]==[135,89,58,3]
    b.add("models","chain","把开发输入、同一位置和全换连回原 PR",f"""
    在算子单测与单处替换中选用同一个位置。解码器用中间层，注意力用第 0 层的写入与读取，视觉模型和 AWQ 取首处，嵌入和 Top‑P 只有一处。先定位置，再比较测量层次。不能在各层挑出最慢的一项拼在一起。

    {tab("PR · 算子|来源|开发 ×|可比 / 总数|局部大|稀释|累积|反转|全快 / 慢",data,"llrrrrrrr")}

    开发倍数来自 RQ1，来源列标识进入模型的实现。两个实验的精度、执行分支或输入可不同。全快 / 慢给出全换后超过 ±1% 的设置数。局部大要求两次确认加速超过 1.10× 或耗时增加超过 20%，有两份旧基线时两者都要满足。后页给出其他三列的定义。

    **首批完整记录。** 281 个设置中有 261 个可以同时比较三阶段。8 项实际绕过代码，9 项重复旧基线不稳，3 项数值检查未过。后者包括注意力同一输入的两种实现来源，以及 Top‑P 一项筛查轮失败。其余 135 项达到局部门槛，89 项稀释，58 项累积，3 项反转。现象可重叠。

    最后两行分别是重复测量的提取版注意力与诊断对照 †。下两页的汇总去掉这两行。
    ""","TRANSFER.md VIEWS.md transfer.py transfer_settings transfer_summary transfer_views",kind="dense")

    base=one(V,view="distinct",rule="base")
    assert [int(base[k]) for k in ("eligible","multiple","large","diluted","accumulated","aligned","reversed",
                                    "diluted_multi","large_multi")]==[211,178,110,81,52,47,3,79,100]
    b.add("models","steps","局部大变动会在全网留下什么结果？",f"""
    取 12 个改动。分页注意力保留 Git 版，移除有冗余尾部计算的诊断对照。227 项中 211 项对三个层次都有可用的观测。表内用 **设置数 / 不同 PR 数**。同一 PR 可以出现在多格，不能将右侧数字相加。

    ### 从单测看全换

    {tab("起点|设置|全换快|全换慢|带内|未定",transitions("local"))}

    **稀释。** 110 个单测达到大变化门槛，81 个仅换同一位置后，整模时间变化的区间落在 ±1% 内。其中只考虑有多个调用位置的设置则为 79/100。扩大到全换，有 29/110 仍或重新进入带内。其余 101 个单测没过大变化门槛，其中 3 个全换变慢，都来自 INT8 输入量化。

    ### 从单处看全换

    {tab("起点|设置|全换快|全换慢|带内|未定",transitions("one"))}

    **累积。** 有多个位置的 178 个设置中，52 个满足三个条件。单处在带内，全换超过带宽，同一计时块中全换相对单处的增量也沿同方向超过全旧耗时的 1%。这些设置来自 7 个 PR，44 次节约、8 次增加。47 次和单测的大变化方向一致。用“单处耗时差 × 层数”来定义累积会漏掉异质的调用。

    **反转。** 3 个设置单处慢、全换快，两端都超过 1%。若比较单测和全换，有 5 个局部回归却全换变快。两种定义的反转都只见于 GroupNorm。观察到这个机制，尚不足以证明反转在其他算子上常见。
    ""","BASELINES.md TRANSFER.md VIEWS.md transfer_transitions transfer_views transfer_settings",kind="dense")

    sensitivity=[]
    for name,key,mode in (("12 个改动","distinct","base"),("单测再要求 2 μs","distinct","floor"),
            ("整模逐请求复核","distinct","every"),("注意力改用提取版","released_attention","base"),
            ("只用开发放行项","admitted","base"),("开发放行且有回归","admitted_loss","base"),
            ("开发放行且无回归","admitted_no_loss","base"),("开发未放行","not_admitted","base")):
        r=one(V,view=key,rule=mode)
        sensitivity.append((name,r["eligible_prs"],r["eligible"],f'{r["diluted"]} / {r["large"]}',
                            f'{r["accumulated"]} / {r["multiple"]}',r["accumulated_prs"],r["reversed"]))
    b.add("models","step-sensitivity","改变样本或提高门槛，哪些现象还在？",f"""
    这些汇总是在看到三个阶段的配对结果后加做的。分母随问题而变。稀释只在局部有大变化时才有定义，累积只比较有多个位置的设置。表中列出每种限制下实际支持累积的不同 PR 数。

    {tab("范围|PR|可比项|稀释 / 局部大|累积 / 多处|涉及 PR|反转",sensitivity,"lrrrrrr")}

    第二行要求两轮单测在所有可用旧基线上耗时差至少 2 μs。第三行要求每条确认请求的结果都满足整模判据。两种检查单独进行。第六、七行按 RQ1 其他输入上是否有确认回归拆分第五行，后四行沿用原门槛。

    ### 为什么开发放行与模型选型要分开看

    **通过开发测试且有其他输入回归的 4 个 PR。** 59 个设置中，24 个全换变慢，19 个全换变快。若单看“这个 PR 已出现过回归”就整项拒绝，会连有收益的设置一起排除。

    **通过开发测试且没有观察到其他回归的 6 个 PR。** 118 项中 28 项全换变快，87 项在带内，3 项未定。这里没有确认的全换损失。仍有 28 项从单处带内到全换获得累积收益。

    **未通过开发测试的 2 个 PR。** 一项 RMSNorm 的开发加速仅 1.007×，在 9 个设置中全换却能节约超过 1% 时间。改变程序进入模型的位置和运行条件，同一门槛就可能错过实际收益。

    这是有目的挑选的案例。不同组的算子和模型构成也不同。不能据此估计开发门槛或附加测试对新项目的预测准确率。
    ""","VIEWS.md transfer_views.py transfer_views transfer_transitions transfer_summary",kind="dense")
