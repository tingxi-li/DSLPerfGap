"""An unchanged GPU grid near a host mask boundary."""
from statistics import median
from book import TABLES,fmt,rows,tab,yes
from nmsdoc import STATUS,link

STATIC={"early":16320,"middle":16384,"late":16448}
POLICY={"native":"原环境",**{k:f"{v:,}" for k,v in STATIC.items()}}
CENTERS=tuple(STATIC.values())
SIZES=(16319,16320,16383,16384,16385,16447,16448)


def ready():
    return (TABLES/"nms_heap_effects.csv").is_file()


def lookup(geometry="disjoint"):
    data=rows("nms_heap_effects",geometry=geometry)
    index={(t["mode"],int(t["pr"]),int(t["n"])):t for t in data}
    assert len(index)==len(data)==(84 if geometry=="disjoint" else 24)
    return index


def mark(t):
    label=t["decision"]
    if label in ("invalid","unstable"):
        return STATUS[label]
    return fmt(t["ratio"])+STATUS[label]


def ms(t,k):
    return fmt(float(t[k+"_us"])/1000)


def cells(g,p,m,n):
    t=g[m,p,n]
    return (ms(t,"old"),ms(t,"new"),mark(t))


def headline(b):
    if not ready():
        return
    g=lookup()
    chart=[]
    for n in SIZES:
        bytes_=int(g["native",8766,n]["bytes"])
        grid=(n+63)//64
        assert bytes_==8*n*grid
        chart.append((f"{n:,}",grid,fmt(bytes_/2**20,4),*(mark(g[m,8766,n]) for m in POLICY)))
    evidence=[]
    moved=0
    robust=0
    for m,k in STATIC.items():
        for n in (k-1,k):
            evidence.append((POLICY[m],f"{n:,}",*cells(g,8766,m,n),*cells(g,0,m,n)[:2]))
        a,z=g[m,8766,k-1],g[m,8766,k]
        moved+=int({a["decision"],z["decision"]}=={"loss","gain"})
        robust+=int({a["strict"],z["strict"]}=={"loss","gain"})
    b.add("mechanism","nms-heap","只多一个框，性能反转跟着哪个边界走？",f"""
    Torchvision {link(8766)} 将非极大值抑制（NMS）的筛选从 CPU 移到 GPU。旧版把重叠掩码传回主机。每行需 ⌈框数 / 64⌉ 个 64 位数。16,383 和 16,384 个框都用 256 × 256 的线程块网格，掩码却在后者达到 32 MiB。固定 FP32、互不重叠和严格递减分数，短输入是长输入的前缀。

    {tab("框数|列数|MiB|原环境|16,320|16,384|16,448",chart)}

    末四列是新版与旧版的耗时比。↑ 慢逾 20%，↓ 加速逾 1.10×，? 未定，~ 基线不稳。后三列在独立进程里移动 glibc 的内存映射门槛，放在列名所指框数与前一框之间。每个位置单独比较两侧，排除掩码网格变化。

    {tab("设置位置|框数|旧 ms|新 ms|耗时比|临时目标 ms|复用目标 ms",evidence)}

    末两列完全去掉 NMS，仅将同样大小的张量传回主机。每处改动在两个独立确认进程和两份旧版下都须过线。三个静态门槛有 {moved} 处的相邻输入产生反转，多重比较检查保留 {robust} 处。原环境随进程历史变化，单列观察。
    ""","NMS_HEAP.md nms_heap_effects nms_heap_transitions nms_heap_runs",kind="dense")


def transfer(b):
    g=lookup()
    data=[]
    probes=rows("nms_heap_probes",moment="after",geometry="disjoint")
    for m in POLICY:
        for n in (16383,16384):
            copy=g[m,0,n]
            op=g[m,8766,n]
            def select(t,k):
                vals=[q for q in probes if q["mode"]==m and int(q["n"])==n and q["arm"]==t[k] and q["run"]!="0"]
                assert sorted(q["run"] for q in vals)==["1","2"]
                return vals
            def faults(t,key):
                return fmt(median(int(q["faults"]) for q in select(t,key)),1)
            mapped=sum(int(q["mapped"])>=int(q["bytes"]) for q in select(copy,"old"))
            data.append((POLICY[m],f"{n:,}",str(mapped)+"/2",faults(copy,"old"),faults(copy,"new"),
                         faults(op,"old"),faults(op,"new"),ms(copy,"old"),ms(copy,"new")))
    obs=rows("nms_heap_probes")
    assert len(obs)==1944
    assert len({r["glibc"] for r in obs})==1 and all(r["page"]=="4096" for r in obs)
    glibc=obs[0]["glibc"]
    b.add("mechanism","nms-heap-copy","主机临时缓冲区做了多少额外工作？",f"""
    单看 16,383 与 16,384 个分离框。除去 NMS 计算，把同样大小的连续 CUDA 张量复制到每次新建的普通 CPU 张量，或复用已写过的 CPU 张量。复用的初始分配在计时外。两种结果均检查内容。另在计时前后调用，取进程的轻微缺页数和映射量变化。

    {tab("位置|框数|映射|临时|复用|旧筛选|新筛选|临时 ms|复用 ms",data)}

    映射指临时目标返回时，进程的映射分配量至少增加掩码字节数的次数。这里取两个确认进程计时后各一次，排除首次接触缓冲区的影响。中间四列是这两次的轻微缺页数中位数。页面大小 4 KiB。32 MiB 相当于 8,192 页。旧筛选和新筛选均测完整调用，含掩码构造。

    **控制范围。** 静态进程使用 [glibc {glibc} 的分配参数](https://sourceware.org/glibc/manual/latest/html_node/Malloc-Tunable-Parameters.html)，固定 128 MiB 回收门槛，每个条件开始前请求释放空闲堆空间。原环境保留自身策略。只有三个静态条件之间的分配门槛是单独操纵的变量。

    缺页是操作系统记录的进程事件，可能包含周边运行时工作，不能逐页归给某个核函数。单独复制不含筛选阶段，耗时不能直接与核函数时间拼接。分配器、驱动或机器改变后需重测。
    ""","NMS_HEAP.md nms_heap_probes nms_heap_effects nms_heap_runs",kind="dense")


def controls(b):
    g=lookup()
    same=lookup("same")
    v=[]
    for m in POLICY:
        for n in (16383,16384):
            v.append((POLICY[m],f"{n:,}",*cells(g,1704,m,n),*cells(same,8766,m,n)))
    summary=[]
    cases=rows("nms_heap_transitions")
    assert len(cases)==141
    for relation,title in (("size","加一框"),("allocator","换门槛")):
        for p,pr in ((8766,"#8766"),(1704,"#1704"),(0,"只拷贝")):
            q=[t for t in cases if t["pr"]==str(p) and t["relation"]==relation]
            simple=[t for t in q if yes(t,"decision_flip")]
            fixed=[t for t in simple if t["mode1"]!="native"]
            summary.append((title,pr,len(q),len(simple),len(fixed),sum(yes(t,"strict_flip") for t in fixed)))
    b.add("mechanism","nms-heap-controls","同一个分配边界，换一项改动或一组框",f"""
    第一组改测 {link(1704)}。它减少 GPU 上生成掩码的工作，新旧版均把掩码传回 CPU。第二组仍测 {link(8766)}，只改为全部重叠的框。保留框数从全部变成一个。旧版、新版为完整调用的毫秒数。↑ 慢逾 20%，↓ 加速逾 1.10×，? 未定，~ 基线不稳。

    {tab("位置|框数|分开旧|分开新|#1704|重叠旧|重叠新|#8766",v)}

    {tab("对照|对象|总对数|反转|仅静态|再加校正",summary,"llrrrr")}

    加一框含三个指定相邻对、16,384 到 16,385 的网格变化，以及全重叠时的中心对。换门槛在每个输入上两两比较三种固定设置。反转须两端分别确认回归和加速。只拷贝比较复用与新建目标。各对共享数据。

    每个进程预热三次，测 23 组随机配对同步墙钟。两轮确认在每种旧版下分别取第 7 和第 17 位。再加校正使用第 3 和第 21 位，覆盖 108 个设置、两个分母、两轮和两端。均保留重复基线检查。
    ""","NMS_HEAP.md nms_heap_effects nms_heap_transitions nms_heap_runs",kind="dense")


def full(b):
    if ready():
        headline(b)
        transfer(b)
        controls(b)
