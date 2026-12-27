"""Recompute the pilot panels from the audited, older GPU runs."""
from statistics import median

from book import fmt, pct, rows, one, tab, yes, figure
from figures import Canvas, TEAL, INK, GREY, PALE, BLUE, RUST, PAPER, LINE, pos


def decisions(b):
    modes=[("random_evict","随机输入，扫缓冲区"),("random","随机输入，立即复测"),
           ("replay_evict","真实输入，扫缓冲区"),("replay","真实输入，立即复测"),("module","模块")]
    costs=rows("historical_costs")
    table=[]
    for key,title in modes:
        def sel(tol,gate):
            return one("historical_summary",tolerance=tol,gate=str(gate),phase=key,budget="0.01")
        row=sel("protocol",1.1)
        assert row["within_band"]==row["admitted"] and row["trials"]=="32" and row["failed"]=="0"
        table.append([title,*(sel("protocol",g)["admitted"] for g in (1.0,1.1,1.25)),row["same_pick_both"],
                      sel("strict",1.1)["admitted"],fmt(median(float(x[key+"_s"]) for x in costs))])
    focus=rows("historical_decisions",tolerance="protocol",model="qwen",site="swiglu",tokens=8192,
               phase="replay_evict",gate="1.1")
    assert len(focus)==2 and all(q["pick"]=="tile" for q in focus)
    change=[(j+1,pct(1/float(r["gain"])),pct(r["module_ratio"]),pct(r["relative"],3),
             pct(r["lo"],3)+" 至 "+pct(r["hi"],3)) for j,r in enumerate(focus)]
    b.add("models","single-site","真实模型只换一处，怎样选才算有收益？",f"""
    **先看保留的单点试验。** 对 Qwen2.5‑0.5B 的 5 种长度和 TinyLlama‑1.1B 的 3 种长度，分别替换一次词嵌入或中间层的 SwiGLU。每处有 5 个实现，含原版。每轮用 8 份 GovReport 文档选型、16 份新文档测整模。两轮共 32 次选择。旧录制没有锁频，以下重算单列，与新旧 PR 的直接测量分开。

    {tab("选型方式|更快|1.10×|1.25×|同选|严验|秒",table)}

    前三列数字为达到相应门槛并改选的次数。同选为 16 对重复决策中两轮都改选且选中同一实现的对数。严验在原来的相对 L2 门槛上增加逐元素检查，容差为 0.001 × (1 + |参考值|)。两列都用 1.10×。时间为一次选择中该阶段计时部分的墙钟中位数，未分摊准备成本。测整模约 {fmt(median(float(x["full_s"]) for x in costs))} 秒。

    **1.10× 门槛下，每一种选择所产生的替换，整模区间都在 ±1% 内。** 真实张量扫过 256 MiB 缓冲区后，16 次激活选择全部切换，16 次查表选择全部保留原版。换成模块时间作门槛时，最快只到 1.084×，没有替换。

    ### 一次约 39% 的局部降幅去了哪里

    Qwen 预填充 8192 token，独立测量保留两个分开的激活输入。两轮均选中 TileLang 版本。模块还包含上游投影、输出投影、归一化与残差。表中百分比均为耗时变化。

    {tab("轮次|选型时的算子|留出模块|留出整模|整模 95% 区间",change)}

    逐元素检查会改变候选集合。放宽到激活相对 L2 ≤ 0.002、最终 logits ≤ 0.005 所得到的局部收益，需要与原有数值要求一起解释。单点结果也不能据此推断全层替换会无效。
    ""","BRIDGE.md historical_decisions historical_summary historical_agreement historical_correctness historical_costs",
          kind="dense")


def locality_plot(index):
    c=Canvas("old-lookup","原生查表耗时随词表行频次变化",281)
    project=pos(0,103,136,657)
    c.text(0,16,"索引分布",15,GREY,600)
    c.text(136,16,"四条请求展平，32,768 个位置 · μs",15,INK,700)
    c.end(772,16,"两次测量",15,GREY,600)
    c.xaxis(project,[0,20,40,60,80,100],29,248)
    for i,(key,title) in enumerate(index.items()):
        pair=rows("historical_locality",model="qwen",tokens=32768,distribution=key,phase="evict",arm="inc")
        assert len(pair)==2
        vals=[float(x["us"]) for x in pair]
        y=48+36*i
        c.text(0,y+5,title,16)
        tint=TEAL if i<4 else BLUE
        c.rect(136,y-8,project(median(vals))-136,16,PALE)
        for val,shift in zip(vals,[-4,4]):
            c.line(project(val),y+shift-4,project(val),y+shift+4,tint,3)
        c.end(772,y+5," / ".join(fmt(v) for v in vals),16,tint,700)
    return c.finish()


def locality(b):
    index={"real":"真实索引","permuted":"打乱顺序","remap":"重新编号","balanced":"摊平频次",
           "random":"均匀随机","zero":"同一行"}
    table=[]
    for k,t in index.items():
        line=[]
        for model,n in (("qwen",8192),("qwen",32768),("tiny",8192)):
            cases=rows("historical_locality",model=model,tokens=n,distribution=k,arm="inc")
            for phase in ("evict","repeat"):
                group=[x for x in cases if x["phase"]==phase]
                assert len(group)==2
                line.append(fmt(median(float(q["us"]) for q in group)))
        table.append([t,*line])
    b.add("mechanism","locality","查表时，同一批词表行也会有不同代价",f"""
    保留原试点的一项输入对照，在固定的预训练权重上调用原生查表。先改变访问顺序，再问固定访问到的行集合而改变频次，能否观察到额外差异。每个模型用两轮共 48 份文档，加上单点选型的 48 份，共 96 份不同文档。以下为历史未锁频测量。

    {figure(locality_plot(index),"Qwen2.5‑0.5B。短线为两轮中位数，每轮六组输入，每组 19 个区块。计时前访问 256 MiB 缓冲区。")}

    **打乱索引和摊平频次都保留了出现过的行。** 前者保留直方图，后者让每行出现次数最多相差一次，另行打乱顺序。Qwen 这组的不同索引数中位数为 3748 和 3847.5。与打乱相比，摊平频次后两轮都多用约 5 μs。均匀随机访问约 29,450 行，还会引入行集合与行数的变化。

    {tab("分布|Q8 扫|Q8 热|Q32 扫|Q32 热|T8 扫|T8 热",table)}

    时间为两轮中位数的平均，单位 μs。Q8 为 Qwen 单条 8192 token，Q32 合并四条。T8 为 TinyLlama 四条合并。“扫”表示扫过缓冲区，“热”指立即复测。小输入下，同一变化的方向和量级可能不同。

    重新编号在这项历史对照中只换索引值，可能换掉查表结果。新的锁频实验同时重排权重，能保持原有输出。这里改变的是同一个实现的绝对耗时，下一步检验这种变化是否影响新旧实现之间的比值。
    ""","LOCALITY.md historical_locality historical_folds INDEX.md",kind="dense")
