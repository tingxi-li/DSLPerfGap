"""Local Markdown → A4 with internal links, figure and page-bound checks."""
from html import escape
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import markdown
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright
import pymupdf

from book import CHAPTERS, HERE, FIGURES, ROOT, TITLE, SUBTITLE, PDF


def toc_html(book, key):
    parts = []
    for n, title, _, group in book.toc(key):
        parts.append(f"<h3>{n}　{escape(title)}</h3>")
        for i, p in group:
            parts.append(f'<a href="#{p.key}"><span>{escape(p.title)}</span><b>{i:02d}</b></a>')
    return f'<nav>{"".join(parts)}</nav>'


def body(book, p):
    title = f"<h2>{escape(p.title)}</h2>"
    if p.kind == "toc":
        return title+toc_html(book,p.key)
    if p.kind == "cover":
        title = f"<h1>{TITLE}</h1><div>{SUBTITLE}</div>"+title
    md = markdown.markdown(p.text, extensions=["tables", "sane_lists", "fenced_code"])
    soup = BeautifulSoup(md, "html.parser")
    assert not soup.find_all(["h1", "h2"]), (p.key, "unintended heading")
    for el in soup.find_all("a"):
        href = el["href"]
        if href.startswith("#"):
            assert href[1:] in book.seen, href
        elif not href.startswith("https://"):
            assert (ROOT/"analysis"/href).exists()
            el.unwrap()
    for image in list(soup.find_all("img")):
        parent = image.parent
        assert parent.name == "p" and len(parent.contents) == 1
        path = (HERE.parent/image["src"]).resolve()
        assert path.parent == FIGURES and path.suffix == ".svg"
        node = soup.new_tag("figure")
        node["data-name"] = path.stem
        svg = BeautifulSoup(path.read_text(), "html.parser").svg
        svg["viewBox"] = svg["viewbox"]
        del svg["viewbox"]
        node.append(svg)
        caption = soup.new_tag("figcaption")
        caption.string = image["alt"]
        node.append(caption)
        parent.replace_with(node)
    return title+str(soup)


def html(book):
    sheets, outline = [], []
    data_label = "Data and methods" if book.english else "数据与方法"
    last = None
    for idx, p in enumerate(book.pages):
        n, title, en = CHAPTERS[p.chapter]
        if last != p.chapter:
            outline.append([1, f"{n}   {en if book.english else title}", idx+1])
            last = p.chapter
        outline.append([2, p.title, idx+1])
        header = (f'<header><strong>DSLPerfGap</strong><span>／　A100</span>'
                  f'<b>{en}</b>' + ('' if book.english else f'<span>{title}</span>') + '</header>')
        foot = '<footer><span>GPU Kernel Regression Testing　 /　 2026.12</span>'
        if "toc" in book.seen:
            active=next((k for k,pages in book.sections.items() if p.key in pages),"toc")
            if p.kind!="toc":
                foot+=f'<a href="#{active}">目录</a>'
            else:
                compact=len(book.sections)>=10
                if compact:
                    foot=foot.replace("GPU Kernel Regression Testing","DSLPerfGap")
                    foot+='<span>目录</span>'
                for j,k in enumerate(book.sections,1):
                    if k!=p.key:
                        label=f"{j:02}" if compact else f"目录 {j}"
                        foot+=f'<a href="#{k}">{label}</a>'
        for chap, text in (("changes","RQ1"), ("mechanism","RQ2"), ("models","RQ3")):
            if chap in book.seen and chap != p.key:
                foot += f'<a href="#{chap}">{text}</a>'
        foot += f'<b>{idx+1:02}　/　{len(book.pages):02}</b></footer>'
        source = ""
        if p.refs:
            source = f'<aside><b>{data_label}</b>'+''.join(f"<span>{escape(k)}</span>" for k in p.refs)+"</aside>"
        sheets.append(f'<section id="{p.key}" class="{p.kind}">{header}'
                      f'<article>{body(book,p)}</article>{source}{foot}</section>')
    lang = "en" if book.english else "zh-CN"
    text = f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8">'
    text += f"<title>{TITLE}</title><style>{(HERE/'print.css').read_text()}</style></head>"
    return text+'<body>'+''.join(sheets)+'</body></html>', outline


LAYOUT = r"""() => {
 const result = [];
 for(const sheet of document.querySelectorAll('section')) {
   const body = sheet.querySelector('article');
   const aside = sheet.querySelector('aside,footer');
   const top = body.getBoundingClientRect().top;
   const room = aside.getBoundingClientRect().top-top-15;
   const nav = body.querySelector('nav');
   const largest = nav ? 160 : sheet.classList.contains('cover') ? 161 : 158;
   let size=largest, actual=0;
   for(;size>=133;size--) {
      body.style.fontSize=(size/10)+'px';
      if(nav) nav.style.height=(room+top-nav.getBoundingClientRect().top-1)+'px';
      actual=body.lastElementChild.getBoundingClientRect().bottom-top;
      if(actual<=room && body.scrollWidth<=body.clientWidth+1 &&
          ![...sheet.querySelectorAll('nav a')].some(a=>a.scrollWidth>a.clientWidth+1)) break;
   }
   const issues=[];
   if(size<133) issues.push('overflow');
   if(aside.scrollWidth>body.clientWidth+2) issues.push('long source');
   const bottom=aside.getBoundingClientRect().top-4;
   const left=body.getBoundingClientRect().left, right=body.getBoundingClientRect().right;
   for(const el of body.querySelectorAll('h1,h2,h3,table,p,figure,nav a,pre,li,blockquote')){
     const box=el.getBoundingClientRect();
     if(box.bottom>bottom||box.left<left-1||box.right>right+1||el.scrollWidth>el.clientWidth+1)
        issues.push('out of body: '+el.tagName+' '+el.innerText.slice(0,45));
   }
   for(const svg of body.querySelectorAll('svg')){
     const box=svg.getBoundingClientRect();
     let prior=[];
     for(const label of svg.querySelectorAll('text')) {
        const b=label.getBoundingClientRect();
        if(b.left<box.left-.9 || b.top<box.top-1 || b.right>box.right+.9 || b.bottom>box.bottom+1)
           issues.push('outside plot: '+label.textContent);
        if(label.hasAttribute('transform')) continue;
        for(const [old,c] of prior) {
           if(Math.min(b.right,c.right)-Math.max(b.left,c.left)>1 &&
              Math.min(b.bottom,c.bottom)-Math.max(b.top,c.top)>2)
              issues.push('overlap: '+label.textContent+' / '+old.textContent);
        }
        prior.push([label,b]);
     }
   }
   result.push({id:sheet.id,size:size/10,fill:Math.round(actual/room*100),issues});
 }
 return result;
}"""


def check(doc, book):
    assert len(doc) == len(book.pages), (len(doc), len(book.pages))
    dests = set()
    for i, page in enumerate(doc):
        words = page.get_text()
        assert "�" not in words and "DSLPerfGap" in words, i
        assert f"{i+1:02}" in words, i
        for link in page.get_links():
            if link["kind"] in (pymupdf.LINK_GOTO, pymupdf.LINK_NAMED):
                assert 0 <= link["page"] < len(doc)
                if book.pages[i].kind == "toc":
                    dests.add(link["page"])
            elif link["kind"] == pymupdf.LINK_URI:
                assert link["uri"].startswith("https://")
            else:
                raise AssertionError(("invalid link", i, link))
        for left, top, right, down, *rest in page.get_text("blocks"):
            assert 15 <= left < right <= page.rect.width-14, (i,left,right,rest[0][:35])
            assert 10 <= top < down <= page.rect.height-10, (i,top,down,rest[0][:35])
    if "toc" in book.seen:
        expected = {i for i,p in enumerate(book.pages) if p.kind != "toc" or len(book.sections)>1}
        assert dests == expected, ("directory links", sorted(dests ^ expected))


def render(book, output=PDF, *, proof=None, strict=True):
    text, bookmarks = html(book)
    if proof:
        proof = Path(proof)
        proof.mkdir(exist_ok=True, parents=True)
        (proof/"book.html").write_text(text)
    with TemporaryDirectory() as tmp, sync_playwright() as library:
        pdf = Path(tmp)/"text.pdf"
        browser = library.chromium.launch(args=["--disable-gpu"])
        try:
            page = browser.new_page()
            page.route("**/*", lambda req:req.abort())
            page.emulate_media(media="print")
            page.set_content(text)
            page.evaluate("document.fonts.ready")
            assert page.evaluate("document.fonts.check('16px Lato') && document.fonts.check('16px \"Noto Sans CJK SC\"','中文标题')")
            plan = page.evaluate(LAYOUT)
            for i, row in enumerate(plan):
                mark = " *" if row["fill"] < 73 or row["size"] < 14 else ""
                print(f"{i+1:02}  {row['id']:18}  {row['size']:.1f} px   {row['fill']:3}%{mark}", *row["issues"][:4])
            if proof:
                (proof/"layout.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2))
            if strict and any(r["issues"] for r in plan):
                raise ValueError("Layout needs attention")
            page.pdf(path=pdf, print_background=True, prefer_css_page_size=True, tagged=True)
        finally:
            browser.close()
        with pymupdf.open(pdf) as doc:
            check(doc,book)
            doc.set_toc(bookmarks)
            doc.set_metadata(dict(title=TITLE+": "+SUBTITLE, author="DSLPerfGap",
                                  subject="GPU kernel regression testing on A100" if book.english else "A100 上的 GPU 内核性能回归测试",
                                  keywords="GPU kernels, regression testing, A100, model performance"))
            output = Path(output)
            output.parent.mkdir(parents=True, exist_ok=True)
            doc.save(output, garbage=4, deflate=True)
    with pymupdf.open(output) as doc:
        check(doc, book)
        assert doc.get_toc() == bookmarks
        print(output, "bytes", output.stat().st_size, "links", sum(len(p.get_links()) for p in doc))
        if proof:
            for i,p in enumerate(doc):
                p.get_pixmap(matrix=pymupdf.Matrix(1.22,1.22)).save(proof/(book.pages[i].key+".png"))
