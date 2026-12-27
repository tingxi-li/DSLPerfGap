"""J2. A later fix provides an external check on the performance mechanism."""
import json
from book import one,rows,yes,link,fmt,pct,tab,figure
from ortdoc import pr
from figures import tile_repair

D="rollback_cases"
S="rollback_summary"


def mechanism(b):
    def count(group,k):
        return sum(yes(x,k) for x in group)
    def cell(i):
        return one(D,index=i,phase="graph")

    summary=[]
    for src,name in (("main","前述 J 组全部输入"),("history","历史公开输入"),("tests","仓库单元测试"),
                     ("scale","放大单元测试"),("edge","切换点两侧"),("align","仅改变指针对齐")):
        g=rows(D,src=src,phase="graph")
        d=rows(D,src=src,phase="direct")
        assert [x["index"] for x in g if yes(x,"confirmed")]==[x["index"] for x in d if yes(x,"confirmed")]
        summary.append((name,len(g),count(g,"confirmed"),count(g,"robust"),count(g,"repaired"),
                        count(g,"residual"),count(g,"introduced")))
    assert len(rows("rollback_checks",valid=1))==1872
    assert len(rows("rollback_layouts"))==2808
    assert count(rows(D,phase="graph"),"confirmed")==25
    b.add("mechanism","repair","九天后，项目自己修复了 Tile",f"""
    2022 年 4 月，ONNX Runtime 合入 {pr(11053)}。九天后的 {pr(11187)} 提到，小输入使一些客户模型变慢，切换线程分配方式后性能恢复。公开信息没有给出客户输入。看到 J 的结果后，我们按同一文件的提交史复验这次修复。

    ### 用前后两次合并还原三个时间点

    A 为原始父提交，B 为优化合并，C 为修复合并。修复的第一父提交与 B 的 Tile 源码、调用依赖和抽取编译单元一致。下表按图回放，两种计时找到完全相同的 25 个 B/A 回归。

    {tab("输入来源|项数|B/A 回归|严格|修复|C/A 回归|C/B 回归",summary)}

    **修复判据。** 同一输入上 B/A 确认回归，C/B 的两个区间上界都低于 1，C/A 的两个上界都不超过 1.20。这允许修复后仍有小幅损失。全组 1,872 轮输出与保护区检查通过，2,808 个实际发射网格都符合事先计算的路径。

    **从何处取一个额外测试。** {pr(11053)} 的 18 个公开尺寸都没有确认损失。更早的 {pr(6376)} 却已有 1 × 1 × 12,800、沿中间轴复制 200 次的输入。沿用它就能看到 B/A 为 {fmt(cell(60)["before"],3)}，C/A 为 {fmt(cell(60)["after"],3)}。换成 {pr(6561)} 的 5 行，B/A 为 {fmt(cell(61)["before"],3)}，方向反转。

    这 156 项包含有目的的压力测试，不能拿 25/156 估计线上回归率。修复也不增加独立 PR 分母。
    ""","ROLLBACK.md ort_public.csv rollback_grid.csv rollback_checks rollback_layouts rollback_cases",kind="dense")

    assert count(rows(D,phase="graph",src="scale",member="repeats"),"confirmed")==9
    assert not count(rows(D,phase="graph",src="scale",member="input"),"confirmed")
    b.add("mechanism","tile-same","输出逐位相同，优化前后耗时比相差百倍",f"""
    从优化合并时保留的 11 个非空、非恒等单元测试出发。把输出扩至至少 262,144 个元素。一边把放大倍数乘入最后一个重复轴的复制次数，另一边事先在同一轴扩充输入。计时只含 Tile。两边输出的形状、数值与摘要均相同。

    {figure(tile_repair(),"每行是一对独立构造，横轴为对数刻度。重复形状对应不同复制参数。实线为 1，虚线为 1.20。两点重合时上下错开。")}

    **最小的例子。** 把 3 个输入值视为一组。复制 87,384 次，优化后从 8.2 升到 767.0 µs，修复后为 7.2 µs。先把同一组重复到 87,384 个值，再复制 3 次，优化前后都为 8.2 µs。首行两项 B/A 按配对计，相差约 {fmt(float(cell(64)["before"])/float(cell(65)["before"]),0)} 倍。

    **哪个分支有问题。** 增大复制次数触发了全部 9 个复制分支回归。通用路径的两项均未触发。提前扩充输入时，11 项均未触发。这个干预同时改变了输入读量和并行划分，不能单独确定原因。下一步只切换实现路径。
    ""","rollback_tests.csv rollback_design.py rollback_runs rollback_cases ROLLBACK.md",kind="dense")

    def point(i):
        r=cell(i)
        return (f'{r["width"]} × {json.loads(r["extra"])[0][1 if i<100 else 0]}',
                r["vector"],r["blocks"],*(fmt(r[k],2) for k in ("old_us","new_us","input_us","output_us","fix_us")))
    decision=one(S,index=107,phase="graph",left="from_output",right="fix")
    assert yes(decision,"robust") and count(rows(D,phase="graph"),"choice_loss")==1
    b.add("mechanism","tile-switch","让同一输入切换线程分配方式",f"""
    旧版 A 按输出元素分工。优化 B 的快速复制分支改为按输入向量分工，每个线程负责多份复制。修复 C 会先算按输入分工需要的线程块数，少于 128 块时，改为按输出分工，每个线程处理 4 个结果。

    ### 固定数据，只改修复版的两个分派判断

    {tab("宽 × 复制次数|向量宽|输入块|A|B|强制输入|强制输出|C",[point(i) for i in (10,11,12,16,106,107)])}

    各耗时单位为 µs。末维从 1,023 加到 1,024，向量宽从 1 增到 4，按输入发射的网格由 4 块减至 1 块。B 的时间随之翻倍，强制按输出发射则看不到这个峰。宽 16 的极端例子也可由同一干预消除。没有对硬件利用率作直接测量。

    ### 修复了损失，阈值就处处合适吗

    最后两行只差 4 个输入值，恰好跨过 127 → 128 块。C 由按输出切到按输入，耗时从 50.2 增到 64.5 µs。保持按输出分工，两边都约 50.2 µs。上侧 C 相对强制输出的配对耗时比为 {fmt(decision["ratio"],3)}，两轮下界的较小值为 {fmt(decision["lower"],3)}。C 相对最早父提交仍无回归。

    18 对切换点中，低侧有 5 项按 1.10× 标准确认选择有利。高侧只有上面这项确认选错且超过 20%。另 6 组对照只改指针对齐，从而改变向量宽，18 项均无确认选错。只记录一条阈值或只记录输出规模都可能遗漏实际路径。
    ""","rollback_build.py rollback_cases rollback_summary rollback_layouts",kind="dense")
