"""Secondary matching analysis over explicit workload coordinates."""
from book import fmt, link, one, pct, rows, tab, yes


def description(table, a, label):
    x=one(table,pr=a["pr"],index=a["best_"+label],study=a["study"])
    return x


def sensitivity(b):
    labels={"cohort":"A　全部","new":"A　其中新增","history":"B　FlagGems",
            "dispatch":"C　FlashInfer","lineage":"D　注意力","native_new":"E　新增 CUDA",
            "native_repeat":"E　重测 #20331"}
    def line(arm,kind="single",scope="all"):
        return one("match_summary",subset=arm,kind=kind,selection="complete",scope=scope)

    summary=[]
    for arm,label in labels.items():
        r=line(arm)
        summary.append((label,f'{r["eligible"]} / {r["n"]}',r["contrasts"],r["sensitive"],
                        r["both_stable_gain"],r["stable_reversal"],r["first_sensitive"]))
    table=rows("identity_sensitivity")
    assert len(table)==9 and {(x["held"],x["gain"],x["loss"],x["sensitive"]) for x in table[1:]}=={
        ("473","338","11","34")}
    b.add("changes","coordinates","只改一项参数，相对表现会变多少？",f"""
    只比较同一改动内参数一致、唯独一个标量值不同的输入。数组中只改一个元素也算，改变数组长度或同时换多项不算。使用完整网格，包含未放行的 PR。比较的对象是两端各自的新旧耗时比 r。

    {tab("网格|可比／完整|输入对|敏感|两端加速|反转|首对敏感",summary)}

    **敏感**要求同一端的 r 在两轮确认中都比另一端大 20% 以上，且通过同时界限。**两端加速**还要求两端都能确认至少 1.10× 加速。**反转**要求从该加速跨到耗时增加超过 20%。三项均按至少存在一对的改动数计算。一个 PR 可能同时有多类输入对。

    **如何控制挑选极值的影响。** 对预定的 1483 个输入，将 0.05 分配给所有输入、两轮和双侧。每端 31 个配对比值取第 4 和第 28 个顺序统计量。用高端下界除以低端上界，取两轮的较小值。依赖轮内计时对的独立性，跨输入无需独立。原始中位数达到要求的 A 组改动有 41 个，经此控制剩 34 个。若只看每个 PR 原始索引最小的一对，则为 15 个。

    排除开发输入后，A 仍有 33/51 个可比改动敏感，B 为 14/26。只考虑已放行改动且保留开发输入时，A 为 30/46，B 为 12/20。看过 A 至 E 的结果才设计此分析，各组网格密度不一。

    **重复输入。** {link("FI",588)} 以不同模型名列出四组参数相同的输入。A 按参数去重后从 642 组变为 638 组。保留开发输入，其他重复组的 8 种保留方案都得到 338/473 个额外输入加速、11 个回归，敏感 PR 仍为 34 个。
    ""","MATCH.md match_summary match_prs IDENTITY.md identity_map identity_sensitivity")

    counts=[]
    for dim,zh in [("geometry","尺寸"),("precision","数值格式"),("layout","布局"),
                   ("distribution","输入分布"),("setting","算子选项")]:
        a=line("cohort",dim)
        c=line("history",dim)
        counts.append((zh,a["contrasts"],f'{a["sensitive"]} / {a["eligible"]}',a["stable_reversal"],
                       c["contrasts"],f'{c["sensitive"]} / {c["eligible"]}' if int(c["eligible"]) else "—"))
    token=[]
    for x in sorted(rows("pairs",study="cohort",pr=6818),key=lambda r:int(r["index"])):
        if "e72_k6_bf16" not in x["name"]:
            continue
        token.append((x["name"].split("_")[0][1:],fmt(x["old_us1"]),fmt(x["new_us1"]),
                      pct(x["ratio1"],1),pct(x["ratio2"],1),
                      "回归" if yes(x,"harmed") else "加速" if yes(x,"certified_gain") else "未达标"))
    assert len(token)==6
    b.add("changes","coordinate-types","尺寸、精度和输入分布的证据并不均衡",f"""
    下表按每个标量的语义分组，分母为能提供该类比较的 PR。一个 PR 可以出现在多行。数值格式包括量化编码，选项包括归约轴、分组和 top‑k。A 的 1288 对中，约 88% 仅改变尺寸。

    {tab("变化项|A 对数|A 敏感／可比|A 反转|B 对数|B 敏感／可比",counts)}

    ### 从明显变慢到明显加速，中间还有一段过渡区

    在 {link("TRT",6818,"TensorRT‑LLM #6818")} 中，固定 72 个专家、top‑6 和 BF16，只变 token 数。微秒为第一确认轮的两端中位时间。百分比取配对比值的中位数，末列按主研究的两轮规则。

    {tab("Token|旧 μs|新 μs|第一轮|第二轮|判定",token,"rrrrrc")}

    两端最远的一对通过更严的同时界限。384 个 token 时，两轮点估计都超过 20% 回归线，但置信下界未同时过线。看见梯度和统计确认是两件事。

    **补充一种数值格式的反转。** A 的精度对照没有通过同时界限的敏感项。在 E 中重测 {link("vLLM",20331)}，把行数和宽度都固定在 4096，FP16 两轮分别为 −20.39%、−20.59%，改为 FP32 后为 +34.26%、+33.94%。网格中缺少对照会掩盖这类变化。
    ""","match_summary match_edges pairs native_cells MATCH.md")

    case={2087:("FG","排序"),2308:("FG","RMSNorm"),11370:("FG","RMSNorm"),
          12858:("FG","all"),56478:("vLLM","分组量化"),25775:("SGL","路由")}
    near=[]
    edges=rows("match_edges",adjacent=1)
    for x in rows("match_prs",kind="adjacent",scope="all",sensitive=1):
        pr=int(x["pr"])
        e=next(t for t in edges if t["study"]==x["study"] and t["id"]==x["id"]
               and t["a"]==x["best_a"] and t["b"]==x["best_b"])
        table="native_cells" if x["study"]=="native" else "pairs"
        a=description(table,x,"a")
        c=description(table,x,"b")
        name,op=case[pr]
        def shift(k):
            return f"{fmt(a[k])} → {fmt(c[k])}"
        near.append((link(name,pr,"#"+str(pr)),op,e["x"]+" → "+e["y"],shift("old_us1"),
                     shift("new_us1"),fmt(x["best_lower"])+"×"))
    assert len(near)==len(case)
    b.add("changes","neighbors","相邻尺寸的差异来自哪一端？",f"""
    在其他参数相同的输入中，取一个整数尺寸恰好为 2 的幂且至少为 8，另一尺寸只差 1。原网格 A 只有 1 个 PR 提供 2 对。B 有 26 个 PR 提供 66 对，C 有 3 个提供 6 对，D 有 9 个提供 9 对，E 有 5 个提供 11 对。

    下表列出通过同时界限的全部 6 个改动，每个取界限最大的一对。旧、新两列是第一确认轮的微秒数，末列为较大 r 除以较小 r 的两轮共同下界。前四行来自 FlagGems，末两行来自 vLLM 和 SGLang。

    {tab("PR|算子|仅变一项|旧 μs|新 μs|差异下界",near,"llrrrr")}

    **旧端变慢。** #2308 的 16 行 FP16 输入中，宽度多一个元素，新端也慢了约 80%。由于旧端慢了 23 倍，相对加速反而大幅上升。第二轮也出现旧端 19.46 → 448.51 μs、新端 15.36 → 26.62 μs。

    **旧端变快。** #56478 的分组量化把行数从奇数改成相邻偶数，新端时间不变，旧端追平。此处是 INT8 对照，原 PR 的公开尺寸来自 FP8 测试。

    **新端变慢。** #25775 固定 4096 个 token 和 top‑10。专家数从 512 变成 513 后，原有加速消失。这种结果可能符合分派设计，仍需说明适用范围。

    > 6 个改动都出现了相对表现差异，没有一对从确认加速跨到确认回归。边界测试可用来确定收益范围，仅凭相邻点之间的差异不应阻止合并。
    ""","MATCH.md match_edges match_prs match_summary pairs native_cells NATIVE.md")


def later(b):
    from book import TABLES
    if not (TABLES/"review_coordinates_counts.csv").exists():
        return
    def count(kind,scope="all",sample="complete"):
        return one("review_coordinates_counts",kind=kind,scope=scope,sample=sample)
    summary=[]
    for label,c in [("所有单项",count("single")),("去掉开发输入",count("single","nondev")),
                    ("仅放行的改动",count("single",sample="admitted")),
                    ("尺寸",count("geometry")),("相邻幂边界",count("adjacent")),
                    ("精度",count("precision")),("布局",count("layout")),
                    ("内容分布",count("distribution")),("选项",count("setting")),
                    ("相同静态分组",count("same_path")),("不同静态分组",count("different_path"))]:
        summary.append((label,c["contrasts"],f'{c["eligible"]} / {c["changes"]}',
                        *(c[k] for k in ("sensitive","both_stable_gain","stable_reversal","first_sensitive"))))
    example=[]
    for pr,param in [(28713,"行数"),(46170,"空间长度")]:
        x=one("review_coordinates_pairs",pr=pr,single=1,stable_reversal=1)
        assert yes(x,"different_path") and not yes(x,"dev")
        sites=[one("review_coordinates_inputs",pr=pr,index=x[tag]) for tag in ("a","b")]
        example.append((f'[#{pr}]({x["url"]})',f'{param} {x["x"]} → {x["y"]}',
                        *(f'{pct(sites[0]["ratio"+k],1)} → {pct(sites[1]["ratio"+k],1)}' for k in "12")))
    b.add("changes","review-coordinates","固定到每项改动 17 个输入，能看到多少反转？",f"""
    I 至 M 每项只用一个开发输入和 16 个留出输入。只要求整组计时可用，保留未放行项，单列过关子集。沿用前页的标量匹配法，将同时界限扩大到两批共 2367 个预定输入，顺序统计量仍取第 4 和 28 位。这是事后分析。

    {tab("条件|输入对|可比／完整|敏感|两端加速|反转|首对敏感",summary)}

    除第二、三行外，下方各行按第一行的全集重新计数。一个 PR 可以同时提供多个维度、多个静态分组的对照。最后一列每项只取一对，尺寸类优先最小相对距离，其他按预设索引。一个 PR 缺少某种匹配时，不能据此认定它对这一项不敏感。

    ### 两个跨越静态分组的反转

    {tab("PR|只改一项|确认一|确认二",example,"llrr")}

    前者固定宽度 513 和 top‑8，后者固定批量 32、通道 512、8 组和 FP32。两例都没有用到开发输入。分组取自源码规则，实际指令、访存和总工作量可能一起改变。后面的干预实验再区分哪些因素足以改变方向。
    ""","REVIEW_COORDINATES.md review_coordinates_inputs review_coordinates_pairs review_coordinates_changes review_coordinates_counts")
