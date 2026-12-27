"""Evidence on the 20 ONNX Runtime changes and the subsequent repair."""
from book import one,rows,yes,link,fmt,pct,tab
from statistics import median

R="https://github.com/microsoft/onnxruntime/"
G="ort_gates"
C="ort_cells"
S="ort_summary"
P="ort_policies"
NAMES=dict(expand="Expand",resize="Resize",scatter_elements="ScatterElements",
           onehot="OneHot",where="Where",transpose="Transpose",tile="Tile",slice="Slice",
           upsample="Upsample",gather_elements="GatherElements",pad="Pad",split="Split")


def pr(n):
    return link("ort",n,"#"+str(n))


def gate(n,mode="graph",panel="dev"):
    return one(G,pr=n,phase=mode,gate=panel)


def cell(n,j,kind="primary",mode="graph"):
    return one(C,pr=n,phase=mode,index=j,relation=kind)


def study(b):
    table=[]
    for mode,gate_name,subset,label in (("graph","dev","all","图回放"),
              ("graph","dev","public","有公开尺寸"),("graph","dev","proxy","其余锚点"),
              ("graph","public","all","整组公开尺寸"),("graph","dev","first","每种算子最早一项"),
              ("direct","dev","all","直接调用")):
        x=one(S,phase=mode,gate=gate_name,subset=subset)
        table.append((label,*(x[k] for k in ("n","admitted","harmed","harm_cases","gain_cases","consistent"))))
    assert len(rows("ort_checks"))==len(rows("ort_checks",valid=1))==22200
    b.add("changes","ort","在 ONNX Runtime 的 20 个改动中复验",f"""
    在已看到前述结果后，另取 [ONNX Runtime 的 CUDA 张量目录]({R}tree/5f0b62cde54f59bdeac7978c9f9c12d0a4bc56db/onnxruntime/core/providers/cuda/tensor)。主线历史上有 104 个改动触及该目录的 CUDA 源文件。26 个标题命中固定的性能词。取两端均有稠密推理实现、输出尺寸可预知等条件下的 20 个 PR，归为 J 组。在本机运行前登记来源、输入和比较规则。

    ### 只改变放行依据或计时方式

    {tab("条件|候选|放行|有回归|慢输入|快输入|严格仍回归",table)}

    每项有一个开发输入和 16 个其他输入。主结果按回放。放行的 15 个 PR 提供 240 个额外输入，6 个确认慢，120 个确认快。15 项在三轮均放行。严格列要求重复放行、稳定旧版对照、超过 2 µs 的损失下界，并同时校正 580 项、两种计时和两轮确认。直接调用多出 Resize，未通过同时校正。

    **两种开发依据。** 9 个 PR 的锚点用了作者写出的尺寸，另 11 个按改动目的自选。按全部 32 个公开示例分组重新放行，额外通过的是 {pr(11374)}。所有公开示例都与同一 PR 的 16 个其他输入分开。原项目的输入数值、硬件、默认数据类型与我们可能不同。

    **测量范围。** 固定编译工具链，保留分派和 GPU 工作，预先准备地址、除数和尺寸。每对使用合并与第一父提交的代码。580 项含诊断，直接执行和图回放前后共 22,200 条实现核对通过。只验证固定输入上的设备路径，不推断整个运行时延迟。
    ""","ORT.md ORT_EXEC.md ort_revisions.csv ort_grid.csv ort_public.csv ort_summary ort_checks",kind="dense")

    matrix=[]
    for x in rows(G,phase="graph",gate="dev"):
        pub=x["anchor"]=="public"
        matrix.append((pr(x["pr"]),NAMES[x["op"]],"公开" if pub else "自选",
                       fmt(x["speed0"],3),fmt(gate(x["pr"],panel="public")["speed0"],3) if pub else "—",
                       "是" if yes(x,"primary") else "否",x["harmful_inputs"],fmt(x["worst"],2)))
    b.add("changes","ort-list","哪些张量改动在开发尺寸之外变慢？",f"""
    首轮加速倍数分别按单点和整组公开案例计算。后者用几何平均并要求每个耗时比不超过 1.20。放行列按单点。最后两列列出每个 PR 的 16 个其他输入，即使该 PR 未放行。

    {tab("改动|算子|锚点|单点 ×|整组 ×|放行|慢|最差 r",matrix,"lllrrcrr")}

    例如 {pr(8928)} 的主输入已明显变慢，额外输入虽有 6 个损失，不能将它计为放行后漏掉的回归。另一方面，Split 的 1.095× 离门槛很近，不能先四舍五入再决定是否放行。
    ""","ort_gates ort_cells ort_public.csv",kind="dense")

    def vals(n,j):
        r=cell(n,j)
        return tuple(fmt(r[k],3) for k in ("old_us","new_us","ratio","lower","delta_lower"))
    targets=[(4012,1,"4 个索引，深度 2"),(4989,2,"32 × 48，首轴"),
             *( (11053,j,f"复制宽 {n:,}") for j,n in zip((10,11,12,16),(1023,1024,1025,16)) )]
    evidence=[(pr(n),label,*vals(n,j)) for n,j,label in targets]
    assert all(yes(cell(n,j),"robust") for n,j,_ in targets)
    b.add("changes","ort-cases","同是超过 20%，损失可相差三百多倍",f"""
    六个确认损失涉及三个算子。下表列出各轮中位数的中位数及两个确认进程中较小的下界。耗时比用配对值。左、右两列下界分别针对比值与绝对差。

    {tab("PR|额外输入|旧 µs|新 µs|r|r 下界|Δ 下界 µs",evidence,"llrrrrr")}

    **OneHot。** 输出的非选中位置都为零。新版先清空缓冲区，再写入所选位置。开发输入有 8 × 128 个索引、深度 30,522。只剩 8 个输出元素时，多一个操作的成本就值得检查。下界仅比 2 µs 多 0.048 µs，不能凭这一项判断用户可感知。

    **GatherElements。** 开发点为 1,024 × 2,048、末轴、64 位索引。表中小例还换了轴和索引宽度。因此主网格只证明存在反转，不能区分这三个因素各自的作用。

    **Tile。** 前三项各复制 512 次。末项复制 65,536 次。合并前后都只用一个 GPU 核，后文另测上游修复。

    ### 同一作者或实现连续修改会不会主导结果

    放行的 15 项覆盖 10 个算子、7 个提交作者标签。三个回归涉及两个标签。逐个删去任一标签，仍有 1–3 个回归。先按每个算子的最早一项筛选，10 个放行，2 个回归。算子、贡献者和项目都存在重叠。
    ""","ort_summary ort_gates ort_cells ort_runs ort_layouts",kind="dense")


def budget(b):
    table=[]
    for k,label in (("minimum","从小到大"),("maximum","从大到小"),("extremes","交替两端"),
                    ("boundary","先测边界"),("path","优先新路径"),("uniform","均匀随机")):
        def p(n):
            return one(P,subset="graph",policy=k,unit="queries",budget=n)
        def counts(n):
            z=p(n)
            digits=2 if k=="uniform" else 0
            return " / ".join(fmt(z[v],digits) for v in ("hit","located"))
        table.append((label,*(counts(v) for v in (1,2,3,5)),fmt(1000*float(p(2)["mean_s"]),1)))
    b.add("testing","ort-budget","优先测不同分支，找到的是哪一处回归？",f"""
    在 J 组 15 个过门槛的改动上，回放此前固定的六种顺序。以图回放的 3 个确认回归 PR 为目标。每格为**命中 PR 数 / 定位到确认输入数**。均匀随机为无放回抽样下的精确期望。每个 PR 遇到首个报警即停。

    {tab("排序|1 项|2 项|3 项|5 项|2 项平均 ms",table)}

    两项预算下，优先新路径能报警两次。{pr(4989)} 的第二个输入定位到已确认的损失。另一次报警发生在 {pr(4012)}，位置是 8 × 32 个索引、深度 32。初筛 r = {fmt(cell(4012,2)["ratio0"],3)}，但两轮确认的下界最小仅 {fmt(cell(4012,2)["lower"],3)}，达不到 1.20。真正能确认的 4 个索引用例排在第四，已因报警停测。

    **边界输入也有选择问题。** 对 {pr(11053)}，边界优先的前两项都走批次复制。它们的末维正是 1,025 和 1,023。到第三项才首次进入有损失的单次整体复制。两项内六种方法均没有命中这个 PR。

    五项预算时，最小优先和交替两端各准确定位 2 个，优先新路径只定位 1 个。这个样本不足以证明某种排序稳定领先。可以分别检查分支和边界，做政策比较时应保留首次报警和精确定位两个指标。

    末列按记录的测试成本重放，包含两种计时、正确性检查和有时附带的对照实现，不含整套构建成本。
    ""","ort_policies ort_strategy ort_grid.csv ort_cells policies.py",kind="dense")


def controls(b):
    tabrows=[]
    for n,j,label in ((8408,0,"Pad，空间填充"),(12175,0,"Split，三等分"),
                      (10891,0,"Transpose，FP16"),(10891,17,"Transpose，FP32"),
                      (11374,0,"Gather，末轴"),(11374,17,"Gather，倒数第二轴"),
                      (13641,0,"Slice，倒数第二轴"),(13641,17,"Slice，末轴")):
        a,c,d=[cell(n,j,k) for k in ("primary","control","vs_new")]
        tabrows.append((pr(n),label,fmt(a["ratio"],3),fmt(c["ratio"],3),fmt(d["ratio"],3),
                        fmt(d["lower"],3),fmt(d["upper"],3)))
    b.add("mechanism","ort-controls","禁用一条新分支，收益还剩多少？",f"""
    每次只改合并版的一个选择，与原始新旧两端在相同输入上配对。A 是父提交，B 是合并版，C 是干预。最后两列为 C/B 的两轮区间外包络。这里用回放结果。

    {tab("PR|场景|B/A|C/A|C/B|下界|上界",tabrows,"llrrrrr")}

    **改用新版本的通用分支。** Pad 的通用分支让几乎全部收益消失。在其余适用的 10 项上，弃用空间填充特化也全部确认变慢。Split 旧代码已经有等分特化，推理调用者仍走通用实现。把新版切回通用实现后，表中约 9% 的耗时下降也消失。

    **只缩小转置分块。** 同一公开输入 3,072 × 64 × 512，把新版从 32 改成 16，保留每个线程处理 4 个元素。FP16 变慢约 13%，FP32 约 1%。块大小解释了一部分收益，不能单独解释全部提升。

    **禁止合并连续维度。** 后四项的 C/B 都接近 1。虽然同样使用维度合并，不能据此把收益都归给这一步。切换 Gather 的轴还同时改变了输入布局。其两项按整组能通过门槛，但第一项单独不能通过。

    除 Pad 外，表中维度来自各 PR 公开示例。计时排除元数据准备，不含 CPU 侧准备更快或更慢的影响。
    ""","ORT_EXEC.md ort_public.csv ort_bind.py ort_cells ort_layouts",kind="dense")
