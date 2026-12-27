"""Focused standalone evidence from the two additional upstream repositories."""
from argparse import ArgumentParser
from pathlib import Path

from book import Book,CHAPTERS,ROOT,TABLES,one,rows,yes
import burstdoc
import fwgeodoc
import fwbranchdoc
import biasdoc
import warperdoc
import vtracedoc
import shiftdoc
import taildoc
import launchdoc
import frameworkdoc
from typeset import render

MD=ROOT/"analysis/merge_framework_zh.md"
PDF=ROOT/"work/framework-study.pdf"


def compile_book():
    b=Book()
    a=frameworkdoc.summary()
    paired=rows("fw_published_panels",strict=1)
    assert len(paired)==6 and sum(int(x["harm"]) for x in paired)==3
    assert a["primary"]=="22" and a["harm"]=="8"
    b.add("start","framework-start","公开配置都加速，换个输入还会更快吗？",f"""
    **来自 OneFlow 和 Paddle 的 40 项历史优化**　·　A100 单机复测

    在可以逐行核对公开性能数字的改动中，有 6 项在作者报告和本机重放的每个配对配置上都达到 1.10 倍加速。每项再测 16 个事先留出的输入，**3 项在其中出现超过 20% 的确认回归**。单次和重复调用都能在这 3 项中找到反例。

    ### 合并前还需要知道什么

    - **是否会漏。** 从 37 项数值与启动检查完整的改动出发，22 项在指定开发输入上达标，8 项在其他输入上确认回归。这组更宽的模拟筛查包含上面的公开配置子集。
    - **测什么。** 若每项最多再测两次，基于实际启动的分组可以定位 6 个回归。若只给 100 ms 并计入图捕获，它只能定位 2 个。按大小交替能定位 5 个。
    - **慢在哪里。** 切换执行参数并核对实际启动。另把宿主端提交与设备执行分开，检查相同 GPU 工作是否会因为测量接口出现不同结论。

    两个新项目单独统计，保留不可比较的尝试。每个 PR 只计一次。采用历史实现的独立绑定、固定编译环境和可复核的前向输入。放行指本研究重放的规则，未推定项目原有 CI 或线上服务采用同一判据。
    ""","FRAMEWORKS.md FRAMEWORK_EXEC.md framework_summary fw_published_panels fw_budget_limits",kind="cover")
    b.add("start","toc","目录与证据索引","",kind="toc")
    frameworkdoc.main(b)
    burstdoc.main(b)
    burstdoc.budget(b)
    frameworkdoc.matched(b)
    burstdoc.host(b)
    fwgeodoc.geometry(b)
    fwbranchdoc.section(b)
    biasdoc.section(b)
    warperdoc.section(b)
    vtracedoc.section(b)
    shiftdoc.section(b)
    launchdoc.section(b)
    taildoc.section(b)
    rank={label:i for i,label in enumerate(CHAPTERS)}
    b.pages.sort(key=lambda p:rank[p.chapter])
    return b


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--preview",type=Path)
    p.add_argument("--markdown",action="store_true")
    a=p.parse_args()
    paper=compile_book()
    paper.save(a.preview/MD.name if a.preview else MD)
    if not a.markdown:
        render(paper,a.preview/PDF.name if a.preview else PDF,proof=a.preview)
