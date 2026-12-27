"""Purpose and evaluation criteria of the targeted studies."""
from book import tab, link


def mechanism(b):
    b.add("mechanism","mechanism","回归的原因，能用哪个对照区分？",f"""
    相同的“耗时超过 1.20 倍”可以来自不同的环节。例如一次注意力改动同时换了算法和缓存布局。如果只比较旧版与新版，观察到的差值包含全部变化。要判断布局能解释多少，必须让新算法再读一次原来的布局。

    ### 从确认输入回到同一份代码

    {tab("起点|待区分的解释|保持不变的条件|只改变什么",[
    (link("Liger",1112),"分块跳变或尺寸本身","固定具体形状、参数与内容","强制小块和大块"),
    (link("vLLM",16828),"分支或缓存布局","固定逻辑历史、后缀与权重","替换 V 寻址，保留 K"),
    (link("FI",2752),"分布或启动配置","固定同一概率张量与阈值","强制每行块数"),
    (link("vLLM",20331),"读取或写回","固定写回、精度和地址余数","变更归约读取宽度"),
    (link("vLLM",13321),"清零或计算","相同输出初态与输入","清零是否进入计时"),
    (link("FG",12859),"提前结束或掩码","固定命中位置或命中数","移除循环退出与掩码"),
    (link("TRT",6818),"主机等待或设备工作","复用编译产物与逻辑输入","切换同步检查条件")
    ],"llll")}

    表中每个起点都来自 A 或 B 的一个已确认案例。诊断实现由我们在固定版本上做最小干预。每次确认原路径能否在新的计时环境下复现，再解释干预改变了什么。干预、同一 PR 的多个输入、后续修复与原改动均有依赖，不能当作独立发现累加。

    ### 怎样判断证据强度

    **第一步，确认路径。** 检查分派源码、捕获到的真实参数和记录的启动配置。只从形状推算的分支应注明假设，不能与实际触发次数混用。

    **第二步，尝试推翻解释。** 强制相同启动配置、交换实现的一部分、保留不受影响的路径作为对照。若多个因素同时改变，就报告组合的条件效应。无法靠单独干预复现时，保留这个反例。

    **第三步，限定含义。** 静态机器码、寄存器、局部栈、循环次数和发射网格可以说明代码如何生成，不能给出运行时带宽、缓存命中率或实际占用率。设备计时与主机同步另作区分。所有比较固定同一工具链。
    ""","GROUP.md CACHE.md AIR.md CONTROLS.md DISTRIBUTION.md HOST.md",kind="dense")


def models(b):
    b.add("models","models","如何测量替换范围带来的净变化",f"""
    **为什么必须保持同一旧模型？** 若只换第一层时其余层用原生实现，全换时其余层却以自定义旧实现为基准，两次变化就没有共同的起点。本轮以全部符合条件的位置使用旧实现为起点，只改变哪些位置切到新版。用保留旧路径的第二份图捕获检查计时稳定性。

    {tab("整模实验|PR|设置|一次调用覆盖到哪里",[
    ("实际位置", "1112、8935、20331",19,"视觉或语言模型前向，含一次去噪器调用"),
    ("五个解码器","两项 RMSNorm、三项激活",150,"预填充或给定 128 个历史 token 后一步"),
    ("分页注意力","16828，提取版",24,"固定总长，写入并读取查询后缀"),
    ("分页注意力","16828，Git 版",24,"相同请求，使用提交中的缓存写入"),
    ("AWQ","63590",28,"四个模型，默认路径与显式分支"),
    ("Top‑P","2752",24,"一步解码和概率重归一化，不抽样"),
    ("词嵌入","1046、4579",12,"真实索引，预填充到最后位置的 logits")
    ],"llrl")}

    首批整模实验共 **13 个 PR、281 个设置**。模型、批量、推理阶段、长度或路径的一个组合算一个设置。245 个可以比较部分替换与全换，另 36 个只替换一次。每个 PR 是有目的地选择的，有些没有通过 RQ1 的门槛。#4733 是诊断对照。不同实现来源的 #16828 共享工作负载。

    ### 这批设置的判据

    在筛查进程与两个确认进程中，各取六条请求或批次。每条的 11 个整模配对计时先取比值中位数，再跨六条取中位数。穷举 46,656 种有放回的请求抽样构造条件 95% 区间。除特别说明，点估计为两个确认进程相对主基线的中心均值。

    **判定要同时过三关。** 先验证数值，再确认两份旧基线的耗时比每轮都偏离 1 不到 1%，最后检查两轮区间。补做更严的复核，把分母换成同一块中的第二次旧版捕获，要求四个区间一致。完全在 ±1% 以内与区间跨线分列。再检查逐一去掉请求和逐个请求的结果。

    稳态时间不计入加载、建图、排队或网络。一次前向的收益可能被后续解码抵消，另测完整的预填充与连续解码。同一 PR 的设置相关。后续另选 8 个 PR，分开报告，按各组的实际请求数和计时方式复核。
    ""","SITES.md LM.md ATTENTION.md CACHE.md AWQ.md AIR.md DISTRIBUTION.md BASELINES.md FOLDS.md",
          kind="dense")



def rebuild(b):
    from book import one, rows
    a=one("rebuild_counts")
    t=one("rebuild_families",group="total")
    assert (a["libraries"],a["gpu_libraries"],a["gpu"],a["shared"],a["ordered"])==("86","85","1022","1022","86")
    assert (t["products"],t["device"],t["shared"],t["gpu"],t["ordered"])==("251","246","6304","6304","251")
    extra=[]
    for tag,table,cols in [
        ("排序的 32 位对照","rebuild_radix_control","binary_equal host_equal shared gpu"),
        ("路由算子原始接口","transport_build","same_binary same_host matched sections"),
        ("量化算子混合路径","split_rebuild","binary host identical n")]:
        items=rows(table)
        f,h,s,n=(sum(int(x[key]) for x in items) for key in cols.split())
        assert n==s
        extra.append((tag,len(items),f,h,f"{s} / {n}"))
    assert [x[-1] for x in extra]==["26 / 26","97 / 97","78 / 78"]
    b.add("audit","rebuild","空缓存重建能否得到相同的设备指令？",f"""
    把项目复制到新目录，清空该目录的构建缓存，隐藏 GPU，按记录的 21 个步骤重建。依赖包、工具链与固定的外部源码由同一台机器提供。A 中 53 个优化有显式的 PyTorch 原生扩展构建步骤，先检查这 53 个任务，再扩展到所有预构建库和 8 个可执行文件。

    {tab("核对对象|A 中相同数 / 总数|全部相同数 / 总数|怎样核对",[
      ("整个文件","0 / 86","4 / 251","文件字节的 SHA‑256"),
      ("主机 .text","14 / 86","82 / 251","只取 ELF 的主机代码段"),
      ("设备段名序列","68 / 85","227 / 246","按库内可执行段顺序比较"),
      ("SM80 可执行段","1,022 / 1,022","6,304 / 6,304","逐段核对大小和代码摘要"),
      ("设备代码段序列","85 / 85","246 / 246","段数、大小和摘要顺序一致")
    ],"lrrl")}

    ### 为什么单看文件哈希会误判

    一个优化可以有多个动态库。243 个共享库和 8 个可执行文件里，有 5 个只包含主机代码。其余文件共包含 {int(t["bytes"]):,} 字节 SM80 可执行代码。两次构建的对应段摘要全部一致。部分内部函数名的前缀不同。即便设备指令相同，整个文件也可能不同。

    用 cuobjdump 提取库内 cubin，逐个解析 ELF64 的非空可执行段。4 个 CUB 测试程序各有一个额外的 SM52 空映像，核实不含可执行代码。核对段名和代码时分别计算摘要，保留重复段，不对指令做文本归一化。扩展检查包括干预实现和不一定会被调用的代码。

    ### 这个结果能排除什么

    在同一构建环境下，这批原生扩展的设备指令在另一个构建目录保持一致。仍有 169 个文件的主机代码段不同。动态生成的 Triton 与 Inductor 实现、运行时路径、主机行为和性能复现超出这项检查。

    ### 之后追加的九个库也另行重建

    {tab("不含在以上 251 项中|库数|同文件|同主机段|同设备段数",extra)}

    原始二进制不随报告分发。离线复核读取逐段记录。重新构建需要对应源码、原环境与工具链。
    ""","REBUILD.md REBUILD_ALL.md clean_code.py clean_extended.py rebuild rebuild_counts rebuild_all rebuild_families rebuild_radix_control transport_build split_rebuild",kind="dense")


def hardware(b):
    from book import TABLES,one,rows,fmt
    if not (TABLES/"hardware.csv").is_file():
        return
    t=one("hardware",arm="all")
    inv=rows("inventory")
    codes=rows("protocol_files")
    version=lambda k:{z[k] for z in inv}
    assert all(len(version(k))==1 for k in ("gpu","driver","torch","triton","nvcc","cuda","python"))
    n=inv[0]
    assert n["gpu"]=="NVIDIA A100-SXM4-40GB" and len(inv)==int(t["files"])
    assert t["others"]=="0" and all(t[k]=="1215" for k in ("sm_min","sm_max","mem_min","mem_max"))
    groups=[z for z in rows("hardware") if z["arm"]!="all"]
    largest=sorted(groups,key=lambda z:-float(z["logged_hours"]))[:8]
    stats=[(z["arm"],z["files"],fmt(z["logged_hours"]),fmt(z["peak_gib"]),z["n_hw"],z["temp_max"])
           for z in [*largest,t]]
    b.add("audit","clock-audit","每段计时实际用的是什么机器和环境",f"""
    核查 {len(groups)} 组、{len(inv):,} 份原始日志。所有进程报告相同设备、驱动、CUDA 运行时、编译工具、Python、PyTorch 和 Triton 版本。按各进程日志内时长求和。下表按耗时列出前八组，末行统计全部。显存取记录中的最高分配值。

    {tab("日志组|文件|小时|显存 GiB|监测次数|最高温 ℃",stats)}

    **设备。** {n["gpu"]}，驱动 {n["driver"]}，CUDA 运行时 {n["cuda"]}，NVCC 12.8.93，Python {n["python"]}，PyTorch {n["torch"]}，Triton {n["triton"]}。{int(t["n_hw"]):,} 次监测中，SM 和显存频率均为 1,215 MHz，均未发现其他计算进程。锁定了 SM 频率，该机不支持相应的显存锁频请求。离散采样不能证明采样之间完全没有变化。

    **归档。** 验证 {len(set(z["protocol"] for z in codes))} 份校验清单。{t["archived"]} 份日志引用过保留的历史脚本。分析器逐项核对摘要，禁止混入预检计时。{t["n_invalid"]} 条记录显式标记无效，可能来自同一设置的不同阶段或多个对照。研究分母按各实验的资格规则计算。

    **执行分工。** 研究者给出试点、评审意见与研究问题。OpenAI Codex 协助设计和执行追加实验、阅读公开证据、实施数值核对、汇总数据并撰写本报告。PR 语义与证据匹配仅有一轮辅助标注，投稿前仍需人工独立复核。
    ""","README.md locked.sh environment.txt audit.py hardware inventory protocol_files",kind="dense")
