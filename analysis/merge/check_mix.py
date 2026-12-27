"""Audit every visible plot point, confirmation gate, URL, export and body layout."""
from math import isclose
import csv
from tempfile import TemporaryDirectory
from pathlib import Path

from mix_view import load_mix

STATES={"invalid":"数值未通过","unstable":"旧版漂移","inside":"在范围内","unresolved":"区间跨线"}
STEPS="""
xs=>xs.map(button=>{
  button.click()
  const svg=document.querySelector("#mix-curves svg")
  const selected=document.querySelector("#mix-picks button[aria-pressed=true]")
  const tab=document.querySelector("#mix-numbers tr.selected")
  return {k:+selected.textContent,
          row:[...tab.cells].map(t=>t.textContent),
          markers:svg.querySelectorAll(".hit").length,
          n:document.querySelectorAll("#mix-slots .second").length,
          state:document.getElementById("mix-state").className,
          change:document.getElementById("mix-change").textContent,
          hidden:document.getElementById("mix-cue").hidden}
})
"""


def body(page,v):
    keys=("mix-arm","mix-style","mix-test")
    arm,style,level=[page.locator("#"+name).input_value() for name in keys]
    assert page.locator("#mix-style").is_disabled()==arm.startswith("order_")
    targets=[t for t in v["cells"] if t["contrast"]==arm and t["style"]==style]
    targets.sort(key=lambda t:t["k"])
    assert page.locator("#mix-pr").get_attribute("href")==v["url"]
    def numeric(x,y):
        assert isclose(float(x.replace("−","-").replace(",","").removesuffix("%").removesuffix(" pp")),
                       y,abs_tol=.005001),(x,y)
    answers=page.locator("#mix-picks button").evaluate_all(STEPS)
    for q,t in zip(answers,targets,strict=True):
        assert q["k"]==q["n"]==t["k"] and q["markers"]==len(targets)
        assert q["state"]==t[level] and q["hidden"]==bool(t["valid"] and t["stable"])
        if q["state"] in STATES:
            assert q["row"][-1]==STATES[q["state"]]
        numeric(q["change"],t["pct"])
        for key,value in zip(("prior_pct","pct","low","high","run1","run2","max_drift"),q["row"][1:-1],strict=True):
            numeric(value,t[key])
    return len(answers)


def download_mix(page,v):
    with TemporaryDirectory() as folder:
        with page.expect_download() as req:
            page.locator("#download-mix").click()
        dest=Path(folder)/"counts.csv"
        req.value.save_as(dest)
        with dest.open(encoding="utf-8-sig",newline="") as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==81 and sum(int(t["selected"]) for t in rows)==1
        for actual,target in zip(rows,v["cells"],strict=True):
            assert actual["url"]==v["url"] and float(actual["balance"])==v["balance"]
            for k,val in target.items():
                assert (float(actual[k])==val if isinstance(val,float) else actual[k]==str(val)),(k,actual[k],val)


def verify_mixtures(page,names,tables,partial):
    records=load_mix(names,tables,partial)
    assert page.evaluate('JSON.parse(document.getElementById("mixset").textContent)')==records
    tab=page.locator("#view-mix")
    if not records:
        assert partial and not tab.is_visible()
        return
    tab.click()
    size=0
    page.set_viewport_size(dict(width=1070,height=840))
    for key,v in records.items():
        page.locator("#mix-model").select_option(key)
        for arm in page.locator("#mix-arm option").evaluate_all("xs=>xs.map(t=>t.value)"):
            page.locator("#mix-arm").select_option(arm)
            for mode in ("spread","group") if not arm.startswith("order_") else ("group",):
                if not arm.startswith("order_"):
                    page.locator("#mix-style").select_option(mode)
                for name in ("material","sign"):
                    page.locator("#mix-test").select_option(name)
                    size+=body(page,v)
        download_mix(page,v)
        assert "undefined" not in page.locator("#mix-study").inner_text()
        page.locator("#mix-arm").select_option("new")
        page.locator("#mix-picks button").nth(2).click()
        before=page.url
        page.reload()
        assert page.url==before and page.locator("#mix-model").input_value()==key
        assert page.locator("#mix-picks button[aria-pressed=true]").inner_text()=="2"
        page.locator("#mix-curves svg .hit").nth(1).click()
        assert page.locator("#mix-picks button[aria-pressed=true]").inner_text()=="1"
        for width in (320,355,390,480,546,625,710,859,980,1140):
            page.set_viewport_size({"width":width,"height":935})
            page.emulate_media(color_scheme="dark" if width%2 else "light")
            for mode in ("spread","group"):
                page.locator("#mix-style").select_option(mode)
                assert page.evaluate("document.documentElement.scrollWidth")<=width,(width,key,mode)
                assert page.evaluate('''[...document.querySelectorAll("#mix-curves text")].every(x=>{
                  const box=x.getBoundingClientRect()
                  return box.left>=0 && box.right<=window.innerWidth})''')
            page.locator("#mix-style").select_option("spread")
    page.locator("#view-pos").click()
    assert page.locator("#mix-study").is_hidden() and page.locator("#position-study").is_visible()
    assert size==162*len(records)
    print("mixed forward comparisons checked",size,"before and after numerical gates")
