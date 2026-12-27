"""End-to-end, no-GPU validation of the full-model results viewer."""
from argparse import ArgumentParser
import csv
import json
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright
from check_effect_grid import verify_grid
from impact import OUT, TABLES, STATES, NAMES, collect, csvrows
from check_mix import verify_mixtures
from check_prefix import verify_prefix
from check_warnings import compare as verify_warnings

LABELS = dict(faster="耗时下降",slower="耗时上升",inside="幅度在范围内",unresolved="区间跨线",
              unstable="旧基线不稳",invalid="数值未通过")
SCRIPT = r"""
arr=>arr.map(([study,code,model,key,mode,band])=>{
  const e=id=>document.getElementById(id)
  const set=(id,value)=>{
    const box=e(id)
    if (box.value===value) return
    box.value=value
    if(box.value!==value)throw Error(id+" "+value+" missing")
    box.dispatchEvent(new Event("change"))
  }
  set("change",code+"."+study)
  set("model",model)
  set("setting",key)
  set("reference",mode)
  set("margin",band)
  const parse=(x)=>Number(x.textContent.replaceAll(",","").replace("−","-").replace("%",""))
  const quality=Array.from(e("plot").querySelectorAll(".paperrow"),x=>[
    x.firstChild.textContent,parse(x.children[2]),x.lastChild.textContent,
    x.querySelector(".marks").getAttribute("aria-label")
  ])
  return [quality,e("matrix").querySelector("tr.selected button").textContent,
     e("local").querySelectorAll("tbody tr").length,e("forecast").querySelectorAll("tbody tr").length,
     e("forecasting").hidden,e("origin").href,
     ["matched","stock"].map(id=>Array.from(e(id).querySelectorAll("tbody tr"),r=>parse(r.cells[2]))),
     e("adopt").hidden,e("source-note").textContent,e("relative").textContent]
})
"""


def ident(v):
    return "/".join([v["study"],str(v["pr"]),v["model"],*v["coordinates"].values()])


def verify(page,entries,deep=False):
    assert page.evaluate("JSON.parse(document.getElementById('dataset').textContent)")==entries
    assert len({ident(v) for v in entries})==len(entries)
    cases=[]
    for n,v in enumerate(entries):
        for key in STATES if deep else ["both_material",STATES[n%len(STATES)]]:
            cases.append((v,key))
    checked=0
    for i in range(0,len(cases),12):
        group=cases[i:i+12]
        params=[[q["study"],q["pr"],q["model"],ident(q),*mode.split("_")] for q,mode in group]
        shown=page.evaluate(SCRIPT,params)
        for (v,state),(quality,active,n_local,n_forecast,hidden,href,linked,hide_stock,source,extra) in zip(group,shown,strict=True):
            assert hide_stock==(not v["stock"]) and "undefined" not in source+extra
            m=v["matched"]
            expect=[m["local_ratio"],m["one_ratio"]]+([m["full_ratio"]] if v["n"]>1 else [])
            for numbers,values in zip(linked,[expect,[t["ratio"] for t in v["stock"]]],strict=True):
                for shown_pct,ratio in zip(numbers,values,strict=True):
                    assert isclose(shown_pct,100*(float(ratio)-1),abs_tol=.005001)
            assert active==v["title"]+" · "+v["input"]
            assert n_local==len(v["op"]) and n_forecast==len(v["forecast"])
            assert hidden==(not v["forecast"]) and href==v["url"]
            for (name,ratio,judgment,aria),p in zip(quality,v["points"],strict=True):
                assert name==p["label"]+" · "+str(p["n"])
                assert isclose(ratio,100*(p["ratio"]-1),abs_tol=.005001),(ratio,p)
                assert judgment==LABELS[p[state]],(state,p,judgment)
                levels=[float(x.replace("−","-").replace("%","").replace(",",""))
                        for x in aria.split("区间 ")[1].split(" 至 ")]
                for x,k in zip(levels,("lo","hi") if state.startswith("main") else ("lower","upper"),strict=True):
                    assert isclose(x,100*(p[k]-1),abs_tol=.005001)
                checked+=1
    print("scope values and intervals checked",checked)


def download(page,entries):
    with TemporaryDirectory() as folder:
        current=page.locator("#change").input_value()
        pr,study=current.split(".")
        group=[v for v in entries if v["pr"]==int(pr) and v["study"]==study]
        with page.expect_download() as req:
            page.locator("#csv").click()
        out=Path(folder)/"export.csv"
        req.value.save_as(out)
        with out.open(encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
        for r,(v,p) in zip(rows,[(v,p) for v in group for p in v["points"]],strict=True):
            assert (r["model"],r["workload"],r["arm"])==(v["model"],v["input"],p["arm"])
            for k,val in v["matched"].items():
                assert r["matched_"+k]==val
            for k,val in p.items():
                if type(val)==float:
                    assert float(r[k])==val
                else:
                    assert r[k]==str(val)
        print("export verified",len(rows))


def audit(path,tables,partial=False,deep=False,capture=None,late=None):
    errors=[];urls=[]
    entries=collect(tables,audit=not partial)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--disable-gpu","--disable-dev-shm-usage"])
        page=browser.new_page(viewport={"width":1240,"height":930},accept_downloads=True)
        page.on("pageerror",lambda exc:errors.append(str(exc)))
        page.on("request",lambda req:urls.append(req.url))
        page.goto(path.resolve().as_uri())
        assert not errors,errors
        if capture:
            page.screenshot(path=capture)
        verify(page,entries,deep)
        for btn in page.locator("#examples button").all():
            btn.click()
            assert btn.get_attribute("aria-pressed")=="true"
        if not partial:
            assert page.locator("#examples button").count()==4
            assert "0 次" in page.locator("#intro").inner_text()
            page.locator("#setting").select_option(label="默认分支 · 256 token")
            assert "168 次" in page.locator("#intro").inner_text()
            page.locator("#examples button").nth(0).click()
            assert "288" in page.locator("#heading").inner_text()
        download(page,entries)
        page.locator("#matrix tr:not(.selected) button").first.click()
        name=page.locator("#setting").input_value()
        page.reload()
        assert page.locator("#setting").input_value()==name
        for width in (320,365,374,390,430,531,600,740,780,990,1200):
            page.set_viewport_size({"width":width,"height":920})
            page.emulate_media(color_scheme="dark" if width%2==0 else "light")
            for choice in page.locator("#change option").evaluate_all("xs=>xs.map(x=>x.value)"):
                page.locator("#change").select_option(choice)
                assert page.evaluate("document.documentElement.scrollWidth")<=width,(choice,width)
                issues=page.locator(".paperrow .cell,.axis-name").evaluate_all(
                    "xs=>xs.filter(x=>x.scrollWidth>x.clientWidth+1).map(x=>x.textContent)")
                assert not issues,(choice,width,issues)
                ticks=page.locator(".tick").evaluate_all(
                    "xs=>xs.map(x=>{let b=x.getBoundingClientRect(); return [b.x,b.right]})")
                assert all(a[1]<=b[0] for a,b in zip(ticks,ticks[1:])),(width,ticks)
        verify_grid(page,entries,tables,partial,deep,late)
        verify_mixtures(page,NAMES,late or tables,partial)
        verify_warnings(page,late or tables,partial)
        verify_prefix(page,NAMES,late or tables,deep)
        assert not errors,errors[:3]
        assert set(x.split('#')[0] for x in urls)=={path.resolve().as_uri()},urls[:6]
        browser.close()
    print("verified",len(entries),"settings, all model groups and layouts offline")


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--tables",type=Path,default=TABLES)
    cli.add_argument("--path",type=Path,default=OUT)
    cli.add_argument("--partial",action="store_true")
    cli.add_argument("--deep",action="store_true")
    cli.add_argument("--capture",type=Path)
    cli.add_argument('--later',type=Path)
    opts=cli.parse_args()
    audit(opts.path,opts.tables,opts.partial,opts.deep,opts.capture,opts.later)
