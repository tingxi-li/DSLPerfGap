"""O–R. Generalization, timing checks and explicit deployment boundaries."""
from collections import Counter
from statistics import median

from book import EXP,TABLES,load,rows,one,yes,tab,fmt,pct
from atendoc import pr


def grouping(b):
    studies=[]
    for name,group,kind in (("aten","K","归一化、Softmax"),("lanes","L","扫描、索引等"),
                            ("lm","M","注意力、路由等")):
        grid=[z for z in load(EXP/(name+"_grid.csv")) if yes(z,"core")]
        pts={z["pr"] for z in grid}
        assert len(grid)==17*len(pts)
        studies.append((group,kind,len(pts),len(pts),16*len(pts),len(grid)))
    assert sum(t[-1] for t in studies)==391
    controls=[("单次，先扫缓冲区","无",1,"与原始结果的差异"),
              ("单次，预热","1 次",1,"前一次访问的作用"),
              ("连续，先扫缓冲区","无",16,"首次代价能否摊薄"),
              ("连续，预热","1 次",16,"连续访问的平均表现")]
    b.add("testing","chain-design","短调用只差几微秒，复测时要改变哪些条件？",f"""
    观察到耗时读数集中在少数取值后，把 K、L 和 M 每项改动的开发输入与全部 16 个留出输入一起复测。即使某个改动没有加速或没有告警，也保留在同一套计时对照中。

    {tab("组|内容|改动|开发|留出|总输入",studies,"llrrrr")}

    每种实现只捕获一次，随后用 [CUDA Driver API](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-driver-api/group__CUDA__GRAPH.html) 将相同子图串联。验证图中每条依赖边，逐个检查子图内的启动配置。每个计时区间只向 GPU 提交一次父图，避免把 Python 提交循环算进连续调用。

    {tab("条件|额外预热|区间内调用|关注点",controls,"lcrl")}

    **配对。** 每个条件都先扫过 256 MiB 缓冲区，再执行表中的预热。每个输入计 31 个块，每块独立打乱四个条件，每个条件再打乱旧版、旧版副本和新版。设备读数按区间总量保存，分析时才除以调用次数。

    **解释。** 多次执行共享地址，可能复用数据。单次与连续之差还包含启动开销的摊薄。没有硬件计数器，无法确认缓存命中率。9 个原地三角矩阵用例从第二次起读到已经置零的部分，另外给出去掉它们的结果。
    ""","CHAIN.md chain.py chain_driver.py chain_tasks.py",kind="dense")


def counts(b):
    src=load(EXP/"snap_sources.csv")
    grid=load(EXP/"snap_grid.csv")
    assert len(src)==10 and len(grid)==151
    body=[]
    for row in src:
        n,m=int(row["n"]),int(row["m"])
        before,even,rnd,ordered=[x for x in grid if x["name"]==row["name"]]
        assert len({x["bag"] for x in (before,rnd,ordered)})==1
        assert len({x["warp_rounds"] for x in (before,rnd,ordered)})==1
        body.append((row["name"],f"{n:,}",fmt(m/n),f"{int(row['max']):,}",fmt(100*int(row["one"])/n,1)+"%",
                     fmt(int(before["max32"])/int(ordered["max32"]),1)+"×"))
    b.add("mechanism","row-vectors","输出一样多，少数长行可能改变并行度的取舍",f"""
    PyTorch {pr(43354)} 生成重复索引。旧版给每行一个线程，新版给每行 32 个线程。把图的每个目标节点当作一行，其入度是需要写出的次数。取 [Stanford SNAP](https://snap.stanford.edu/data/) 的道路、网页、引文三个类别的全部 10 张图，共 {sum(int(x['m']) for x in src):,} 个有向条目。道路文件已含双向记录。

    {tab("图|节点|均值|最长行|单元素行|原序 / 排序",body)}

    **末列是代码推算。** 按源向量相邻 32 行一组，每组取最大入度，再求和。末列比较节点编号顺序与按度排序后的和。例如 Stanford 网页图有约 11.9 倍的差距。若每行单独占一个线程束，则对每行的入度除以 32 向上取整再求和，这个量不随排列而变。两种计算都不代表实测耗时。

    **三重对照。** 保持行数和输出长度，分别均摊、排序和打乱入度。另在相同机器码下交换两版的启动网格。最后固定 1,048,576 行和 4,194,304 个输出，逐步把其他行的单个元素集中到首行，保留所有非空行。图本身只能提示输入的相关性，这些操作才分别检验长行、顺序与网格的作用。
    ""","SNAP.md snap_sources.csv snap_grid.csv snap_sources.py snap_grid.py snap_dispatch.cpp",kind="dense")


def inference(b):
    jobs=load(EXP/"gat_grid.csv")
    assert len(jobs)==16
    table=[]
    for batch in (1,8,64,256):
        test=[v for v in jobs if v["sample"]=="three_hop" and int(v["queries"])==batch]
        assert len(test)==3
        def show(k):
            return " / ".join(f"{int(z[k]):,}" for z in test)
        table.append((batch,show("n"),show("m")))
    b.add("models","gat-design","同一张图用两种格式，哪些调用会消失？",f"""
    把 {pr(43354)} 的两版 CUDA 代码放回框架最内层的索引生成步骤。保留相同的累积和、张量分配和最终选择。用 [PyG 2.7 的 GATConv](https://github.com/pyg-team/pytorch_geometric/blob/2.7.0/torch_geometric/nn/conv/gat_conv.py) 运行 [Cora](https://github.com/kimiyoung/planetoid) 的节点分类前向。给同一批边建立 CSR 和 COO，两边使用相同的非零项顺序。

    ### 取三跳邻域，保留每个目标的完整依赖

    {tab("目标数|三组查询的节点数|三组查询的边数",table,"rll")}

    在公开测试索引里依次划出三组，每组取 256 个节点，用前缀模拟小请求。检查每个目标与完整图 CPU 前向的输出。计时包含所取子图的全部节点，排除子图提取。另将整图复制 8、64、256 次，只用于压力测试。

    **调用位置。** CSR 每层两次展开行指针，另有两次在 Softmax 内展开统计量。分别替换第一个位置、第一层、六个行指针位置、六个 Softmax 位置和全部十二处。COO 作为绕开该操作的对照。Softmax 里保留由输出长度未知带来的主机同步，报告同步前向墙钟时间，另列 CUDA 事件读数。

    **适配限制。** [公开检查点](https://huggingface.co/Anormalmaniac/cora_gat) 给出了权重和部分结构。完整载入参数后，我们在 CPU 试过多种残差和激活顺序。取首个符合公开验证数 406 / 500 的结构。多个候选也核对过测试集。选定结构为 808 / 1,000，与模型卡的 804 / 1,000 有别，只用于同一前向内的性能对照。
    ""","GAT.md gat_assets.csv gat_grid.csv gat_model.py gat_measure.py",kind="dense")


def assignment(b):
    qs=load(EXP/"dispatch_trace_grid.csv")
    assert len(qs)==72 and len({q["prompt"] for q in qs})==18
    entries=[]
    for model,label in (("dsv2lite","DeepSeek V2 Lite"),("gptoss","GPT-OSS 120B"),("qwen3moe","Qwen3 30B"),("qwen36","Qwen3.6 35B")):
        g=[z for z in qs if z["model"]==model]
        assert len(g)==18
        q=g[0]
        entries.append((label,q["experts"],q["top"],q["layers"],sum(int(z["prefill"]) for z in g),
                        sum(int(z["decode"]) for z in g),sum((int(z["decode"])+1)*int(z["layers"]) for z in g)))
    b.add("mechanism","dispatch-data","若优化目标包含省内存，如何看待短输入变慢？",f"""
    [LMDeploy #4529](https://github.com/InternLM/lmdeploy/pull/4529) 明确提到专家数较大时的内存开销。旧路径构造“专家 × token”矩阵并做前缀和。新路径按分块排序，用原子操作计数，再计算区间和位置。允许同一专家内的索引顺序变化。只比较逐元素顺序可能误报错误。

    {tab("路由来源|专家|Top‑K|层数|预填行|解码步|调用数",entries)}

    取 whitebadlabs 的 [路由数据](https://huggingface.co/datasets/whitebadlabs/moe-routing-traces) 中先前按提示标识选好的各组首条记录。四个模型共享 18 个提示，横跨数学、对话和代码。保留每条请求的全部预填行和解码步，逐层保留真实专家编号。记录可能受前缀缓存和生成长度上限影响。

    **核对两种代价。** 在首末两层分别测一次独立调用的 PyTorch 峰值分配增量，预先准备输入并保留返回值。每个解码步分别回放该步的所有路由层，整条序列重复五遍。每个输入都要求索引无遗漏、无重复，专家区间和分配集合正确。

    **两项干预。** 一项跳过块内排序，另一项在分配项较少时缩小分块，再测两项同时改变的情况。保留相同的计数与写回语义。路由记录缺少其余模型计算，累计时间只覆盖路由索引组件。

    数据许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。此处重排和汇总公开的编号，没有重建原始文本。
    ""","DISPATCH_TRACE.md dispatch_trace_grid.csv dispatch_trace_variants.csv trace_sources.csv TRACE.md",kind="dense")


def assignment_controls(b):
    proof=[]
    for name,old,new,block in [("集中，固定",2048,2048,128),("间隔，固定",32768,2048,2048),
                               ("集中，轮换",2048,32768,2048),("间隔，轮换",32768,32768,2048)]:
        proof.append((name,f"{old:,}",f"{new:,}",f"{block:,}",f"{old*64:,}",f"{131072//new:,}"))
    b.add("mechanism","packing-block","同一个计数直方图，分别改变两版的线程分工",f"""
    对 {pr(43354)} 的原始机器码做二因素实验。输入固定 1,048,576 行。两版都启动 2,048 个线程块，每块 512 个线程。旧版每个线程处理一行，一次覆盖全部行。新版每个 warp 处理一行，跨过 32,768 行后继续下一次循环，共做 32 次。

    ### 每段 512 行都恰好写出 2,048 个元素

    例子中每段 32 个非空行，各写出 64 项。其他行写零项。把非空行集中在段首，或每 16 行放一个。每隔 32,768 行，可以沿用该排列，也可把集中区间右移 32 行，或将间隔排列平移一行。到末尾循环回起点。四种输入对旧版的每个线程块都分配等量写入。

    {tab("排列|旧版 warp|新版 warp|新版块数|旧总轮次|新最长轮次",proof)}

    表中只数至少写一次的 warp 与块。旧总轮次把同一个 warp 中最长的写循环次数相加。新最长轮次是单个 warp 在所有迭代中的最多写入轮次。新版总轮次都是 131,072，旧版所有块都有输出。均由代码和输入推出。集中轮换在新版还会改变参与写入的块数。

    **覆盖范围。** 交叉五种平均长度和五种非空比例，另测一组四种排列完全相同的输入。每个测量块内打乱四种排列，共用旧版、副本、新版三张固定的图和同一批缓冲地址。每次记录前将计数、前缀和放回原地址，重置输出，扫过 256 MiB。三个进程分别执行 31 个测量块。

    **实现核对。** 两个独立库里的 CUDA 核函数同名。读取图节点后要求旧版与其副本使用同一句柄，新版使用另一句柄。三个节点都要指向预期的输入、前缀和和输出缓冲区。
    ""","PACKING_ID.md PACKING.md packing.py packing_design.py packing_check.py",kind="dense")
