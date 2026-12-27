"""An A100 case study of the two historical changes to PyTorch TopK."""
from argparse import ArgumentParser
from pathlib import Path
from book import Book,CHAPTERS,ROOT,one
import boundsdoc
from typeset import render

MD=ROOT/"analysis/merge_topk_zh.md"
PDF=ROOT/"work/topk-case.pdf"


def compile_book():
    b=Book()
    a=one("bounds_totals",phase="cold",edge=60314,scope="original",contrast="total")
    v=one("bounds_totals",phase="cold",edge=60314,scope="field",contrast="total")
    assert int(a["gain"])==6 and int(v["loss"])==int(v["strict_loss"])==3
    b.add("start","topk-start","原始测试和随后报告的慢例能同时复现吗？",f"""
    **PyTorch TopK 历史个案**　·　A100　·　372 个输入　·　4 个源代码版本

    [#60314]({boundsdoc.PR1}) 通过减小每块最大线程数来减少寄存器溢出。作者公布了八个输入，六个加速，两个小幅退化。按预设的精度和顺序重建，A100 复测的八个方向全部一致。

    [#63431]({boundsdoc.PR2}) 随后报告了另外四个慢例，并恢复原先的设置。我们在相同的工具链上重放两次提交。三个输入的耗时**增加约 43% 到 46%**，同时界下仍成立。第四个点估计也慢了 21.7%，但下界只有 19.5%，未过确认门槛。

    ### 只保留一半改动时会怎样

    只在旧版二进制上把启动规模从 1,024 个线程限制为 512 个，就足以重现这三个退化。保持实际启动不变，再换到新声明编译的版本，时间反而略降。对原来加速的六个形状，单独限制启动也已经更快。

    ### 这项改动会影响整模吗？

    另在 3 个预训练检测器里替换候选框选择。18 个设置中，索引与最终预测在父版和合并版之间全部相同。选择器在 12 个设置上慢逾 20%，同步整模在 7 个设置上慢逾 1%。只限制父版的启动规模也能复现这 7 个整模回归。

    这是一次已知回归的回溯研究。两次改动属于同一事件，不进入 174 项或另 40 项改动的抽样统计。开发者没有披露所有测试条件，后来的示例也没有给出模型归属。
    ""","BOUNDS.md bounds_reported bounds_totals bounds_evidence.csv",kind="cover")
    b.add("start","toc","目录与证据索引","",kind="toc")
    boundsdoc.section(b)
    b.pages.sort(key=lambda p:list(CHAPTERS).index(p.chapter))
    return b


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--preview",type=Path)
    a=cli.parse_args()
    paper=compile_book()
    paper.save(a.preview/MD.name if a.preview else MD)
    render(paper,a.preview/PDF.name if a.preview else PDF,proof=a.preview)
