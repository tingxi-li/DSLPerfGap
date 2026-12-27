"""M. Historical inference optimizations from LMDeploy."""
from book import EXP,fmt,pct,load,one,rows,tab,yes

REPO="https://github.com/InternLM/lmdeploy"
LABEL={3356:"MoE 分组",3465:"预填充",3510:"分页解码",3814:"RMSNorm",4056:"采样",
       4140:"KV 量化写入",4153:"RMSNorm",4529:"MoE 分组"}


def pr(i,label=None):
    return f"[{label or '#'+str(i)}]({REPO}/pull/{i})"


def frame(b):
    frame=load(EXP/"lm_frame.csv")
    versions=load(EXP/"lm_pairs.csv")
    cases=load(EXP/"lm_grid.csv")
    assert len(frame)==44 and len(versions)==8 and len(cases)==940
    assert sum(yes(t,"include") for t in frame)==8 and len({v["account"] for v in versions})==1
    assert len({v["op"] for v in versions})==6 and all(v["merged"] for v in frame)
    intent={3356:"4,096 行，64 个专家，选 6",3465:"4,096 个词元，因果注意力",
            3510:"单请求解码，总长 32,768",3814:"992 × 128，FP16，连续",
            4056:"64 × 32,768，首位概率为一",4140:"4,096 个词元，8 头，INT8",
            4153:"4,096 × 16 × 128，Q 的视图",4529:"4,096 行，256 个专家，选 8"}
    t=[]
    for p in LABEL:
        g=[x for x in cases if int(x["pr"])==p]
        n=sum(yes(x,"panel") for x in g)
        extra=sum(not yes(x,"core") and not yes(x,"panel") for x in g)
        link,=[v["test_url"] if p not in (3814,4153) else v["new_url"] for v in versions if int(v["pr"])==p]
        t.append((pr(p),LABEL[p],intent[p],f"[{n}]({link})",16,extra))
    assert sum(q[-1] for q in t)==763
    b.add("changes","lmdeploy-frame","同一推理框架中的 8 次改动，涉及 6 条实现路径",f"""
    M 组从 [LMDeploy 的固定提交]({REPO}/commit/c0bdd4ca5e0ea25f872e9933db8a83a06b14d528) 出发追溯 2,246 个第一父提交。202 个涉及 PyTorch 内核目录，44 个标题命中性能关键词。查看源码后选取 2025 年 4 月至 2026 年 4 月的 10 个，排除分布式专家并行和 FP8 各 1 个。其余 8 个 PR 的合并记录和落地 SHA 均相符，来自同一个作者账号。

    {tab("PR|算子|单点选型输入|仓库示例|留出|对照",t,"lllrrr")}

    **开发输入的证据强度。** 选型输入依照改动目标设置。只有 {pr(3814)} 采用源文件计时脚本里的形状及精度，尚不能还原截图对应的完整工作负载。另 7 项均为代理。仓库示例列链接到计时脚本或正确性测试。42 项中有 1 项和单点重合。{pr(4056)} 的正确性用例违反新版所述降序条件，单列检查。选型与留出输入均满足该条件。

    **复用不能增加独立样本。** 两个归一化 PR 和两个专家分组 PR 各自沿用同一实现。相同形状重用同一批数据，逐个对比两次改动的方向。每次改动只取 16 项用于预算比较。763 项机制对照另算。即使找到多处回归，也不能把一个作者当成多个独立团队。
    ""","LMDEPLOY.md LM_EXEC.md lm_frame.csv lm_pairs.csv lm_modules.csv lm_grid.csv",kind="dense")
