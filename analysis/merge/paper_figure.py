"""Verify bounds, labels, vector paths and PDF output for individual paper figures."""
from pathlib import Path
import tempfile

from playwright.sync_api import sync_playwright
import pymupdf

from figures import W


def render(dest,chart,height_units,title,alt,labels,min_paths=80):
    svg=chart().read_text()
    inches=7
    height=height_units/W*inches
    html=f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <style>@page {{size:{inches}in {height}in; margin:0}} body {{margin:0}} svg {{display:block;
    width:{inches}in; height:{height}in; -webkit-print-color-adjust:exact}}</style><body>{svg}</body></html>"""
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as p:
        tmp=Path(folder)/"out.pdf"
        browser=p.chromium.launch(args=["--disable-gpu"])
        try:
            page=browser.new_page()
            page.route("**/*",lambda route:route.abort())
            page.set_content(html)
            page.evaluate("document.fonts.ready")
            boxes=page.evaluate("""() => [...document.querySelectorAll('svg text')].map(t => {
            const q=t.getBBox(); return [q.x,q.y,q.x+q.width,q.y+q.height,t.textContent]; })""")
            for i,(x,y,r,b,label) in enumerate(boxes):
                assert -.2<=x<r<=W+.2 and -.2<=y<b<=height_units+.2,(label,x,y,r,b)
                for l,t,u,v,old in boxes[:i]:
                    assert min(r,u)-max(x,l)<1 or min(b,v)-max(y,t)<1.5,(old,label)
            page.pdf(path=tmp,print_background=True,prefer_css_page_size=True,tagged=True)
        finally:
            browser.close()
        with pymupdf.open(tmp) as doc:
            assert len(doc)==1 and not doc[0].get_images()
            text=doc[0].get_text()
            assert all(t in text for t in labels)
            assert len(doc[0].get_drawings())>min_paths
            doc.set_metadata(dict(title=title,subject=alt))
            dest.parent.mkdir(parents=True,exist_ok=True)
            doc.save(dest,garbage=4,deflate=True)
    print("Verified",dest,len(boxes),"text labels",dest.stat().st_size,"bytes")
