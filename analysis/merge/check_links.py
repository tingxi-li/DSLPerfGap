"""Test both directions of offline navigation. No server or web resources needed."""
from argparse import ArgumentParser
from pathlib import Path
from collections import Counter
import re

from playwright.sync_api import sync_playwright

from explorer import OUT


def check(folder, partial=False):
    explorer=(folder/OUT.name).resolve().as_uri()
    models=(folder/"model-impact.html").resolve().as_uri()
    failed=[]
    remote=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--disable-gpu","--disable-dev-shm-usage"])
        ctx=browser.new_context(offline=True)
        ctx.on("request",lambda req:remote.append(req.url) if req.url.startswith("http") else None)
        review=ctx.new_page()
        impact=ctx.new_page()
        for t in (review,impact):
            t.on("pageerror",lambda e:failed.append(str(e)))
        review.goto(explorer)
        impact.goto(models)
        changes=review.evaluate('JSON.parse(document.getElementById("dataset").textContent).filter(p=>p.deployments)')
        grid=impact.evaluate('JSON.parse(document.getElementById("gridset").textContent).map(t=>[t.series,t.url,t.status])')
        total=Counter((series,url) for series,url,status in grid)
        assert len(changes)==(13 if partial else 21)
        if not partial:
            assert len(total)==21 and sum(total.values())==595
        for i,p in enumerate(changes):
            d=p["deployments"]
            source=p["evidence"]["url"]
            n=total[d["series"],source]
            assert source.startswith("https://github.com/") and d["total"]==n and n>0
            size={"width":[994,370,1340][i%3],"height":920}
            for page in (review,impact):
                page.set_viewport_size(size)
            key=explorer+"#review~"+source.removeprefix("https://github.com/")
            review.goto(key)
            review.wait_for_function("id=>document.getElementById('change').value===id",arg=p["uid"],timeout=3500)
            link=review.locator("#model-link")
            target=link.evaluate("t=>t.href")
            assert target.startswith(models+"#grid~") and link.is_visible()
            impact.goto(target)
            impact.wait_for_function("url=>document.getElementById('picked-link').href===url",arg=source,timeout=3500)
            assert impact.locator("#cross-study").is_visible()
            assert impact.locator("#series").input_value()==d["series"]
            assert impact.locator("#which-pr").input_value()==str(p["pr"])
            assert f"共 {n} 个设置" in impact.locator("#map-count").text_content()
            assert impact.locator("#review-link").evaluate("t=>t.href")==key
            for page in (review,impact):
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1"),(page.url,size)
        if not partial:
            from cases import show
            links=re.findall(r"model-impact.html(#grid~[^)]+)\).*?\| (\d+) \|$", "\n".join(show()), re.M)
            assert len(links)==len(set(links))==20
            assert sum(int(n) for _,n in links)==541
            for anchor,n in links:
                _,panel,pr,*rest=anchor.split("~")
                impact.goto(models+anchor)
                impact.wait_for_function("""([pr,panel])=>document.getElementById('which-pr').value===pr &&
                    document.getElementById('series').value===panel""",arg=[pr,panel],timeout=3500)
                assert impact.locator("#cross-study").is_visible()
                assert f"共 {n} 个设置" in impact.locator("#map-count").text_content()
            print("Direct case links",len(links),"PRs,",sum(int(n) for _,n in links),"settings")
        assert not failed and not remote,(failed,remote)
        browser.close()
    print("Offline round trips",len(changes),"PRs,",sum(p["deployments"]["total"] for p in changes),"model settings")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--folder",type=Path,default=OUT.parent)
    p.add_argument("--partial",action="store_true")
    args=p.parse_args()
    check(args.folder,args.partial)
