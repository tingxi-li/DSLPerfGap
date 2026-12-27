"""Browser equivalence to every paired comparison on the deployment panel."""
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
import csv

from effect_grid import read_csv
from warning_view import REVIEW,MEASURED

# Run on-page to make the test independent of UI event and network round trips.
MATCH = """
list => list.map(([name,subset,band,review,decision,opposed,which])=>{
  const e=k=>document.getElementById("warn-"+k)
  for(const [k,val] of Object.entries({series:name,scope:subset,pr:which,band,review,model:decision,opposed})){
    const t=e(k)
    if(t.value===val)continue
    t.value=val
    if(t.selectedIndex<0||t.options[t.selectedIndex].disabled)throw Error(k+" "+val)
    t.dispatchEvent(new Event("change"))
  }
  const extract=k=>["hit","miss","gain","neutral","unclear","error"].map(f=>Number(e(k+"-"+f).dataset.count))
  const score=e("score")
  return [Number(score.dataset.decided),Number(score.dataset.lower),...extract("review"),...extract("model")]
})
"""


def compare(page,folder,partial=False):
    available=(folder/"deployment_warning_summary.csv").exists()
    assert page.locator("#view-warning").is_visible()==available
    if not available:
        assert partial
        return
    page.set_viewport_size({"width":1200,"height":920})
    page.locator("#view-warning").click()
    keys=("panel","subset","rule","method","opposed")
    target={}
    for level in ("summary","prs"):
        for t in read_csv(folder,"deployment_warning_"+level):
            if t["gate"]!="admitted":
                continue
            identifier=tuple(t[k] for k in keys)+(t.get("pr","all"),)
            assert identifier not in target
            target[identifier]=t
    data=page.evaluate("JSON.parse(document.getElementById('warning-set').textContent)")
    assert len(data)==sum(v["admitted"]=="1" for v in read_csv(folder,"deployment_warning_settings"))
    vectors=[]
    for name,subset,band,method,opposed,pr in target:
        if method!="never" or (pr!="all" and (subset!="all" or opposed!="0")):
            continue
        modes=MEASURED if subset=="clocks" else [k for k in MEASURED if k!="projected"]
        for j,tech in enumerate(REVIEW):
            model=modes[j%len(modes)]
            vectors.append([name,subset,band,"review_"+tech,model,opposed,pr])
    fields=("caught","missed","warn_gain","warn_inside","warn_unresolved","err")
    checked=0
    for offset in range(0,len(vectors),45):
        cases=vectors[offset:offset+45]
        shown=page.evaluate(MATCH,cases)
        for pair,output in zip(cases,shown,strict=True):
            name,scope,band,left,right,opposed,pr=pair
            expected=[]
            for method in (left,right):
                t=target[name,scope,band,method,opposed,pr]
                if method==left:
                    expected.extend((float(t["decided"]),float(t["floor"])))
                expected.extend(float(t[f]) for f in fields)
            assert all(isclose(x,y,abs_tol=1e-9) for x,y in zip(output,expected,strict=True)),(pair,output,expected)
            checked+=1
    assert checked>=140
    page.evaluate(MATCH,[["first","clocks","primary","review_uniform","projected","0","all"]])
    page.locator("#warn-next").click()
    page.locator("#warn-table button").nth(2).click()
    assert page.locator("#warn-table .current").count()==1
    address=page.url
    detail=page.locator("#warn-record").inner_text()
    assert "undefined" not in detail and "NaN" not in detail
    page.reload()
    assert page.locator("#warning-study").is_visible() and page.url==address
    assert page.locator("#warn-record").inner_text()==detail
    assert page.locator("#warn-table .current").count()==1
    for width in (320,355,387,425,550,640,825,940,1180):
        page.set_viewport_size({"width":width,"height":840})
        page.emulate_media(color_scheme="light" if width%2 else "dark")
        for value in ("loss","gain","miss","marked","excluded","any"):
            page.locator("#warn-limit").select_option(value)
            assert page.evaluate("document.documentElement.scrollWidth")<=width,(width,value)
            assert "undefined" not in page.locator("#warning-study").inner_text()
    with TemporaryDirectory() as d:
        path=Path(d)/"settings.csv"
        with page.expect_download() as job:
            page.locator("#warn-export").click()
        job.value.save_as(path)
        with path.open(encoding="utf-8-sig") as f:
            table=list(csv.DictReader(f))
        actual={t["key"]:t for t in table}
        expected={t["key"]:t for t in read_csv(folder,"deployment_warning_settings")
                  if t["panel"]=="first" and t["admitted"]=="1" and t["comparable"]=="1" and t["rule"]=="primary"}
        assert len(actual)==len(table) and actual.keys()==expected.keys()
        for k,x in actual.items():
            t=expected[k]
            assert x["label"]==t["label"] and x["url"]==t["url"]
            for field in (*MEASURED,"review_uniform","forecast","full","single","local","old_us","local_delta"):
                assert (x[field]==t[field]=="" or isclose(float(x[field]),float(t[field]))),(k,field)
    page.locator("#view-pos").click()
    assert page.locator("#warning-study").is_hidden()
    print("Verified warning comparisons",checked,"exported",len(actual))
