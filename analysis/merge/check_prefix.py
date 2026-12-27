"""Check all planned prefixes including inactive and excluded estimates."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv

from prefix_view import load_prefix

SCRUB = """positions=>positions.map(pos=>{
    const field=z=>document.getElementById("prefix-"+z)
    field("count").value=pos
    field("count").dispatchEvent(new Event("input"))
    return {idx:field("n").textContent,effect:field("effect").textContent,
            forecast:field("forecast").textContent,state:field("state").dataset.class,
            bounds:field("bounds").textContent,site:field("here").textContent,
            lines:field("plot").querySelectorAll("circle").length}
})"""


def percentage(label):
    return float(label.replace("%","").replace(",","").replace("−","-"))


def verify_prefix(page,names,folder,deep=False):
    groups=load_prefix(names,folder)
    tab=page.locator("#view-prefix")
    assert tab.is_visible()==bool(groups)
    if not groups:
        return
    tab.click()
    assert page.locator("#prefix-study").is_visible()
    assert page.locator("#views [aria-pressed=true]").count()==1
    total=0
    for panel in groups:
        page.locator("#prefix-setting").select_option(panel["key"])
        data=panel["items"]
        assert page.locator("#prefix-comparison tbody tr").count()==4
        assert page.locator("#prefix-split").is_visible()==(panel["model"]=="resnet" and panel["batch"]==16)
        for method in ("classification","curve","at2"):
            page.locator("#prefix-mode").select_option(method)
            order=list(range(1,len(data)+1)) if deep else [1,len(data)//2,len(data)]
            points=page.evaluate(SCRUB,order)
            for item,k in zip(points,order,strict=True):
                v=data[k-1]
                assert item["idx"]==f"{k} / {len(data)}" and v["site"] in item["site"]
                assert f'计时组 {v["panel"]+1}，' in item["site"]
                assert item["state"]==v[method]
                assert item["lines"]==sum(t["valid"] and t["stable"] for t in data)
                assert abs(percentage(item["effect"])-v["pct"])<=.005001
                assert abs(percentage(item["forecast"])-v["add_pct"])<=.005001
                lead="curve_" if method=="curve" else ""
                for x,y in zip(item["bounds"].split(" 至 "),("lo","hi"),strict=True):
                    assert abs(percentage(x)-v[lead+y])<=.005001
                total+=1
        page.locator("#prefix-first").click()
        page.locator("#prefix-pred").select_option("first_pct")
        page.locator("#prefix-last").click()
        assert abs(percentage(page.locator("#prefix-forecast").inner_text())-data[-1]["first_pct"])<=.005001
        page.reload()
        assert page.locator("#prefix-setting").input_value()==panel["key"]
        assert int(page.locator("#prefix-count").input_value())==len(data)
        assert page.locator("#prefix-mode").input_value()=="at2"
        assert page.locator("#prefix-pred").input_value()=="first_pct"
        page.locator("#prefix-pred").select_option("off")
        assert page.locator("#prefix-baseline").is_hidden()
        page.locator("#prefix-pred").select_option("add_pct")
    page.locator("#prefix-roll summary").click()
    page.locator("#prefix-table tbody button").nth(2).click()
    assert page.locator("#prefix-count").input_value()=="3"
    assert page.locator("#prefix-table .selected button").inner_text()=="3"
    for w in (320,375,414,600,750,768,980,1200):
        page.set_viewport_size({"width":w,"height":920})
        page.emulate_media(color_scheme="dark" if w%2 else "light")
        page.locator("#prefix-first").click()
        assert page.evaluate("document.documentElement.scrollWidth")<=w, w
        size=page.locator("#prefix-plot").bounding_box()
        page.locator("#prefix-plot").click(position={"x":size["width"]-20,"y":60})
        assert int(page.locator("#prefix-count").input_value())>=len(data)-1
    with TemporaryDirectory() as td:
        with page.expect_download() as d:
            page.locator("#prefix-csv").click()
        path=Path(td)/"prefix.csv"
        d.value.save_as(path)
        with path.open(encoding="utf-8-sig",newline="") as f:
            for actual,expected in zip(csv.DictReader(f),data,strict=True):
                for key,value in expected.items():
                    if isinstance(value,(int,float)):
                        assert float(actual[key])==value
                    else:
                        assert actual[key]==value
    for which in ("grid","pos","mix","warning","pos"):
        b=page.locator("#view-"+which)
        if b.is_visible():
            tab.click()
            b.click()
            assert page.locator("#prefix-study").is_hidden() and tab.get_attribute("aria-pressed")=="false"
    print("GroupNorm",len(groups),"deployment curves",total,"position decisions checked")
