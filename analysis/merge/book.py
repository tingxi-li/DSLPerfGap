"""Pages shared by the Markdown edition and the printable report. No GPU imports."""
import csv
from dataclasses import dataclass
from functools import lru_cache
from html import escape
import json
from pathlib import Path
import re
from statistics import median
from textwrap import dedent

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP = ROOT/"experiments/merge"
TABLES = EXP/"results/tables"
FIGURES = HERE/"figures"
MD = ROOT/"analysis/merge_study_zh.md"
PDF = ROOT/"work/merge-study.pdf"
TITLE = "When GPU Kernel Optimizations Regress"
SUBTITLE = "An Empirical Study of Workload Sensitivity and Model-Level Impact"
IBM = "https://github.com/IBM/swe-kernel-bench/tree/d3c2fb0179f9de8ab242b6b83eeb4da96a1797b1"
CHECKER = "https://github.com/IBM/swe-kernel-bench-harness/blob/347c8188ab124311ecf535f81c43a86533cde012/src/swe_kernel_bench_harness/bench_utils.py"
TOGETHER = "https://www.together.ai/blog/road-to-together-compiler"
CHAPTERS = {
    "start": ("00", "研究设计", "Study design"),
    "changes": ("01", "跨工作负载的回归", "RQ1   /   Generalization"),
    "testing": ("02", "预算与检出能力", "RQ1   /   Testing"),
    "mechanism": ("03", "机制与干预", "RQ2   /   Mechanisms"),
    "models": ("04", "模型中的净效果", "RQ3   /   Model impact"),
    "decisions": ("05", "合并决策", "Discussion"),
    "audit": ("06", "补充证据与复核", "Appendix"),
}
REPOS = {
    "FI": "flashinfer-ai/flashinfer", "vLLM": "vllm-project/vllm", "SGL": "sgl-project/sglang",
    "FG": "flagos-ai/FlagGems", "Liger": "linkedin/Liger-Kernel", "TRT": "NVIDIA/TensorRT-LLM",
    "CUB": "NVIDIA/cccl", "FLA":"fla-org/flash-linear-attention",
    "bnb":"bitsandbytes-foundation/bitsandbytes", "ggml":"ggml-org/llama.cpp", "ort":"microsoft/onnxruntime",
}


def load(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=150)
def _read(path, size, modified_ns):
    return load(path)


def rows(table, **filters):
    path=TABLES/(table+".csv")
    stat=path.stat()
    values = _read(path,stat.st_size,stat.st_mtime_ns)
    return [x.copy() for x in values if all(x[k] == str(v) for k,v in filters.items())]


def one(table, **filters):
    data = rows(table, **filters)
    if len(data) != 1:
        raise ValueError((table, filters, len(data)))
    return data[0]


def yes(row, field):
    assert row[field] in ("1", "0", "True", "False"), (field, row[field])
    return row[field] in ("1", "True")


def fmt(val, digits=2, *, signed=False):
    v = float(val)
    s = f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"
    if float(s) == 0:
        return f"{0:.{digits}f}"
    return s.replace("-", "−")


def pct(ratio, digits=2, *, unit=True):
    return fmt(100*(float(ratio)-1), digits, signed=True)+("%" if unit else "")


def triples(row, prefix="ratio", fn=pct):
    return " / ".join(fn(row[prefix+str(r)]) for r in (1, 2))


def link(repo, n, label=None):
    name = label or f"{repo} #{n}"
    return f"[{name}](https://github.com/{REPOS[repo]}/pull/{n})"


def tab(cols, entries, align=""):
    """Create a Markdown table with an explicit alignment for numeric columns."""
    heads = cols.split("|")
    align = align or "l"+"r"*(len(heads)-1)
    assert len(heads) == len(align), cols

    def line(seq):
        fields = [str(x) for x in seq]
        assert len(fields) == len(heads) and not any("|" in x or "\n" in x for x in fields), (cols, fields)
        return "| "+" | ".join(fields)+" |"

    marks = line({"l":":---","c":":---:","r":"---:"}[x] for x in align)
    return "\n".join([line(heads), marks, *(line(entry) for entry in entries)])


def figure(name, alt):
    assert (FIGURES/(name+".svg")).exists()
    return f"![{alt}](merge/figures/{name}.svg)"


def ref(name):
    """A bare stem denotes a data table. Protocol and script names are relative to the study."""
    if name.endswith((".py", ".md", ".csv", ".txt", ".cu", ".cpp", ".cuh", ".jsonl", ".sh")):
        path = EXP/name
    else:
        path = TABLES/(name+".csv")
    if not path.is_file():
        raise FileNotFoundError(path)
    return f"[{name}](../{path.relative_to(ROOT).as_posix()})"


@dataclass
class Page:
    key: str
    chapter: str
    title: str
    text: str
    refs: tuple
    kind: str = ""

    def markdown(self, english=False):
        block = f'<a id="{self.key}"></a>\n\n'
        if self.kind == "cover":
            block += f"# {TITLE}\n\n{SUBTITLE}\n\n"
        block += f"## {self.title}\n\n{self.text}\n\n"
        if self.refs:
            block += ("Data and methods    " if english else "数据与方法　")+" · ".join(map(ref, self.refs))+"\n\n"
        return block


class Book:
    def __init__(self, english=False):
        self.english = english
        self.pages = []
        self.seen = set()
        self.sections = {}

    def add(self, chapter, key, title, md, sources="", kind=""):
        assert key not in self.seen and re.fullmatch(r"[a-z][a-z0-9-]*", key)
        self.seen.add(key)
        assert chapter in CHAPTERS
        sources = tuple(sources.split())
        for data in sources:
            ref(data)
        # Each Python source can indent prose. Keep multi-line Markdown tables flat.
        md = "\n".join(line.strip() for line in md.strip().splitlines())
        assert "；" not in md and "：" not in md, key
        self.pages.append(Page(key, chapter, title, md, sources, kind))

    def paginate(self, capacity=39):
        """Balance the directory, preferring chapter boundaries on equally many sheets."""
        if "toc" not in self.seen or self.sections:
            return
        index=next(i for i,p in enumerate(self.pages) if p.key=="toc")
        active=[p for p in self.pages if p.kind!="toc"]
        if not active:
            raise ValueError("Empty directory")
        assert len(active)==len(self.pages)-1
        # pages, sections broken across pages, squared load, ordered breaks
        solved=[(0,0,0,())]
        for end in range(1,len(active)+1):
            options=[]
            weight=0
            for start in range(end-1,-1,-1):
                current=active[start].chapter
                weight+=10+16*int(start==end-1 or current!=active[start+1].chapter)
                if weight>10*capacity:
                    break
                a,b,c,cuts=solved[start]
                continued=int(start>0 and active[start-1].chapter==current)
                options.append((a+1,b+continued,c+weight**2,cuts+(end,)))
            solved.append(min(options))
        count,_,_,cuts=solved[-1]
        for j,(a,b) in enumerate(zip((0,*cuts[:-1]),cuts,strict=True),1):
            key="toc" if j==1 else "toc-"+str(j)
            self.sections[key]=[p.key for p in active[a:b]]
            title="目录与证据索引"
            if count>1:
                title+="　"+str(j)+" / "+str(count)
            if j==1:
                self.pages[index].title=title
            else:
                assert key not in self.seen
                self.pages.insert(index+j-1,Page(key,"start",title,"",(),"toc"))
                self.seen.add(key)
        assert [k for slot in self.sections.values() for k in slot]==[p.key for p in active]

    def toc(self,key="toc"):
        items = []
        wanted=self.sections.get(key,self.seen)
        for ch, (n, name, en) in CHAPTERS.items():
            all_pages = [(i+1,p) for i,p in enumerate(self.pages) if p.chapter==ch and p.kind!="toc"]
            group = [(i,p) for i,p in all_pages if p.key in wanted]
            if not group:
                continue
            if group[0]!=all_pages[0]:
                name+="（续）"
            items.append((n, name, en, group))
        return items

    def markdown(self):
        sections = []
        for p in self.pages:
            if p.kind == "toc":
                parts = []
                for _, title, _, group in self.toc(p.key):
                    parts.append(f"**{title}**　"+" · ".join(
                        f"[{i:02} {page.title}](#{page.key})" for i,page in group))
                p.text = "\n\n".join(parts)
            sections.append(p.markdown(self.english))
        return "---\n\n".join(sections)

    def save(self, dest=MD):
        self.paginate()
        content = self.markdown().rstrip("\n") + "\n"
        for anchor in re.findall(r"\]\(#(.*?)\)", content):
            assert anchor in self.seen, anchor
        for href in re.findall(r"\]\(([^)]+)\)", content):
            assert href.startswith(("https://", "#")) or (MD.parent/href).exists(), href
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf8")
        print("Markdown", dest, len(self.pages), "pages", len(content), "characters")
