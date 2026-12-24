"""Typeset the A100 report with checked page breaks, local figures and PDF bookmarks."""
import argparse
import base64
from pathlib import Path
from tempfile import TemporaryDirectory

import markdown
import pymupdf
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

SOURCE = Path(__file__).with_name("a100_pilot_zh.md").resolve()
OUTPUT = SOURCE.parents[1] / "work" / "a100-pilot.pdf"
TITLE = "A100 上的内核选型与回归测试"

# First block on each page, running title, chapter. A leading ! selects a figure.
PAGES = [
    ('A100 上的', '研究结论', '00'),
    ('开发形状上的加速', '外部样本与判定', '01'),
    ('!external', '每个改动的开发输入和额外输入', '01'),
    ('固定预算加测', '补测预算与基线', '01'),
    ('按实际顺序', '编译缓存对筛查成本的影响', '01'),
    ('一次误报', '复核一项随顺序出现的警报', '01'),
    ('更多已发布', '扩展样本', '01'),
    ('改换开发输入时', '先测哪一个输入', '01'),
    ('形状不变时', '输入值与编译开销', '01'),
    ('GroupNorm 在哪个', '展平归一化循环', '02'),
    ('一次只改一个因素', '从一处替换到全网替换', '02'),
    ('用额外图片', '按调用形状预测整网损益', '02'),
    ('编译期参数要', '尺寸特化与启动开销', '02'),
    ('分页 attention 的', '从解码到混合批次', '03'),
    ('带 KV 缓存的', '缓存前向与布局', '03'),
    ('同一份缓存', '缓存布局干预', '03'),
    ('真实前向里有多大', '真实请求上的单点选型', '04'),
    ('!selection', '从候选到完整前向', '04'),
    ('留出请求的完整前向计时', '计时开销与索引频次', '04'),
    ('保留原生 FP16', '算术精度与替换范围', '04'),
    ('一次编译环境变更', '在真实模型中重现编译退化', '05'),
    ('若沿用旧环境', '重新验证可用范围', '05'),
    ('同一块 GPU，', '编译器版本与写回方式', '06'),
    ('在 0.1.6.post1 的生成代码上干预', '输出分配与归约布局', '06'),
    ('用 15 个版本', '适用版本与精度要求', '06'),
    ('十组源码', '原生 JIT 复核', '06'),
    ('复核原稿中', '计时与启动边界', '07'),
    ('linear_activation 的收益', '严格配对的融合对照', '07'),
    ('把两个外部改动', '预训练模型的梯度检查', '08'),
    ('为什么继续检查', '下游注意力的数值敏感性', '08'),
    ('对论文的取舍', '论文取舍与测试建议', '09'),
    ('实验开销与范围', '实验开销与复核路径', '09'),
]


def slug(title):
    return "".join(c for c in title.lower().replace(" ", "-") if c.isalnum() or c in "-_")


def local_file(link):
    path = (SOURCE.parent / link.split("#")[0]).resolve()
    if not path.exists() or not path.is_relative_to(SOURCE.parents[1]):
        raise FileNotFoundError(path)
    return path


def content():
    html = markdown.markdown(SOURCE.read_text(), extensions=["tables", "sane_lists"])
    tags = BeautifulSoup(html, "html.parser")
    blocks = [r for r in tags.children if r.name]
    headings = set()
    for i, block in enumerate(blocks):
        if block.name in ("h1", "h2", "h3"):
            key = slug(block.get_text())
            assert key not in headings
            headings.add(key)
            block["id"] = key
        img = block.find("img")
        if img:
            path = local_file(img["src"])
            assert path.suffix == ".png"
            img["src"] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
            block["class"] = "graph"
            block["id"] = "fig-" + path.stem
            if blocks[i+1].name == "p":
                blocks[i+1]["class"] = "caption"
    for i, block in enumerate(blocks):
        for a in block.find_all("a"):
            link = a["href"]
            if link.startswith("#"):
                assert link[1:] in headings, link
            elif not link.startswith("https://"):
                # The Markdown version retains the clickable repository paths.
                a.attrs = {"class": "source", "title": local_file(link).name}
        if block.name == "table":
            count = len(block.select("thead th"))
            label = block.find("th").get_text()
            if label.startswith("PR 和工作负载变化"):
                block["id"] = "pr-list"
            classes = []
            if label.startswith(("维护者面临", "评审关注")):
                classes.append("front")
            if count >= 5 or label.startswith(("PR 和", "总长度")):
                classes.append("tight")
            block["class"] = classes
        if block.name == "p" and block.get_text().startswith("2026-12-24"):
            block["class"] = "stamp"
            block.clear()
            block.append("2026 年 12 月 24 日     /     NVIDIA A100-SXM4-40GB     /     DSLPerfGap")
        if i == 2:
            block["class"] = "lead"
    return blocks


def document():
    blocks = content()
    starts = []
    for prefix, _, _ in PAGES:
        positions = [i for i, b in enumerate(blocks) if
                     (b.get("id") == "fig-"+prefix[1:] if prefix.startswith("!")
                      else b.get_text().strip().startswith(prefix))]
        if len(positions) != 1:
            raise ValueError(f"Page marker {prefix!r} matched {positions}")
        starts.append(positions[0])
    assert starts[0] == 0 and starts == sorted(set(starts))
    starts.append(len(blocks))
    sections, toc = [], []
    for n, (_, title, chapter) in enumerate(PAGES):
        chapter_start = n == 0 or chapter != PAGES[n-1][2]
        toc.append([1 if chapter_start else 2, title, n+1])
        i = starts[n]
        body = "".join(map(str, blocks[i:starts[n+1]]))
        if blocks[i].name not in ("h1", "h2", "h3"):
            body = f"<h3>{title}</h3>" + body
        label = {"00": "摘要", "09": "研究建议"}.get(chapter, "实验记录")
        sections.append(
            f'<section><div class="banner"><b>DSLPerfGap</b><span>A100 &nbsp; / &nbsp; {label}</span>'
            f'<em>{chapter} &nbsp;·&nbsp; {title}</em></div><article>{body}</article>'
            '<footer><span>DSLPerfGap &nbsp; · &nbsp; 2026.12 &nbsp; / &nbsp; A100-SXM4-40GB</span>'
            f'<a href="#{blocks[0]["id"]}">返回摘要</a><b>{n+1:02} &nbsp; / &nbsp; {len(PAGES):02}</b>'
            '</footer></section>')
    css = Path(__file__).with_suffix(".css").read_text()
    html = (f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><style>{css}</style>'
            f'<title>{TITLE}</title></head><body>{"".join(sections)}</body></html>')
    return html, toc


FIT_PAGES = """() => [...document.querySelectorAll("section")].map(section => {
  const body = section.querySelector("article");
  const footer = section.querySelector("footer");
  const room = footer.getBoundingClientRect().top - body.getBoundingClientRect().top - 16;
  for (let size = 105; size >= 85; size--) {
    body.style.fontSize = (size * 0.1375) + "px";
    body.style.setProperty("--unit", size / 100);
    const height = body.lastElementChild.getBoundingClientRect().bottom - body.getBoundingClientRect().top;
    if (height <= room && body.scrollWidth <= body.clientWidth) {
      return [size, Math.round(100 * height / room)];
    }
  }
  return null;
})"""


def check(doc):
    assert len(doc) == len(PAGES)
    for page in doc:
        assert "�" not in page.get_text()
        for link in page.get_links():
            if link["kind"] == pymupdf.LINK_GOTO:
                assert 0 <= link["page"] < len(doc)
        for left, top, right, bottom, *_ in page.get_text("blocks"):
            assert 13 <= left < right <= page.rect.width-12, page.number
            assert 8 <= top < bottom <= page.rect.height-10, page.number


def render(output):
    text, toc = document()
    with TemporaryDirectory() as tmp, sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-gpu"])
        page = browser.new_page()
        page.route("**/*", lambda route: route.abort())
        page.emulate_media(media="print")
        page.set_content(text)
        page.evaluate("document.fonts.ready")
        assert page.evaluate("Array.from(document.images).every(i => i.complete && i.naturalWidth)")
        for i, layout in enumerate(page.evaluate(FIT_PAGES)):
            if layout is None:
                raise RuntimeError(f"Page {i+1} overflows at the minimum scale. Check fonts or page breaks.")
            print(i+1, PAGES[i][1], f"scale {layout[0]}%, fill {layout[1]}%")
        path = Path(tmp) / "report.pdf"
        page.pdf(path=str(path), print_background=True, prefer_css_page_size=True, tagged=True)
        browser.close()
        with pymupdf.open(path) as doc:
            check(doc)
            doc.set_toc(toc)
            doc.set_metadata(dict(title=TITLE, author="DSLPerfGap", subject="A100 先导实验报告"))
            output.parent.mkdir(exist_ok=True, parents=True)
            doc.save(output, deflate=True, garbage=4)
    with pymupdf.open(output) as doc:
        check(doc)
        assert len(doc.get_toc()) == len(PAGES)
        print(f"Wrote {len(doc)} pages to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUTPUT)
    render(parser.parse_args().out)
