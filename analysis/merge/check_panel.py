"""Compare the offline UI with all tabulated minima, manual choices, and archived panels."""
from argparse import ArgumentParser
from math import isclose
from pathlib import Path
from playwright.sync_api import sync_playwright
from augment_view import OUT
from book import rows,one


def check(file):
    errors=[]
    remote=[]
    curves={(x["pr"],mode,int(x["k"])):x for mode,table,column in
            [("g","augment_curves","first"),("t","augment_sum_curves","p0_old_med")] for x in rows(table,field=column)}
    assert len(curves)==17*2*17
    with sync_playwright() as p:
        b=p.chromium.launch(args=["--disable-gpu"])
        t=b.new_page(offline=True)
        t.on("pageerror",lambda e:errors.append(str(e)))
        t.on("request",lambda r:remote.append(r.url) if r.url.startswith("http") else None)
        uri=file.resolve().as_uri()
        t.goto(uri)
        t.evaluate("document.fonts.ready")
        def metric(tag,x):
            v=t.locator("#"+tag)
            assert isclose(float(v.get_attribute("data-value")),float(x),rel_tol=2e-12),(tag,x)
            assert ("refuse" in (v.get_attribute("class") or ""))==(float(x)<1.10 if tag!="cap" else float(x)>1.20)
        def selected():
            return t.locator("#candidates input:checked").count()
        def button(tag):
            return t.locator(f'[data-mode="{tag}"]')
        def pick(tag):
            button(tag).click()
        def fit():
            assert t.evaluate("document.body.scrollWidth <= innerWidth+1"),(t.url,t.viewport_size)
        assert selected()==1 and t.locator("#which").input_value()=="11053"
        metric("cap",one("augment_panels",pr=11053)["maximum"])
        t.locator("#candidates input").nth(1).check()
        assert selected()==2
        metric("mean",one("augment_curves",pr=11053,field="first",k=2)["speed"])
        t.reload()
        assert selected()==2
        t.locator("#candidates input").nth(0).uncheck()
        assert t.locator("#apply").is_visible()
        t.locator("#apply").click()
        assert selected()==1 and t.locator("#candidates input").first.is_checked()
        assert t.locator("#apply").is_hidden()
        for j,panel in enumerate(rows("augment_panels")):
            pr=panel["pr"]
            t.set_viewport_size(dict(width=(1240,910,770,390,320)[j%5],height=(810,890)[j%2]))
            t.emulate_media(color_scheme=("light","dark")[j%2])
            t.locator("#which").select_option(pr)
            assert t.locator("#upstream").get_attribute("href")==panel["url"]
            assert t.locator("#base .example").count()==int(panel["panel"])
            assert t.locator("#candidates .entry").count()==16 and selected()==1
            metric("mean",panel["one"])
            metric("cap",panel["maximum"])
            additions=rows("add_one_examples",pr=pr,metric="G")
            assert t.locator("#added").is_visible()==bool(additions)
            if additions:
                z=additions[-1]
                for name,after in [("fewer",0),("more",1),("fewer",0)]:
                    t.locator("#"+name).click()
                    assert selected()==int(z["k"])+after
                    assert t.locator("#"+name).get_attribute("aria-pressed")=="true"
                    metric("mean",z["after" if after else "before"])
                    assert "refuse" in t.locator("#cap").get_attribute("class")
                    fit()
                pick("slow")
            t.locator("#candidates summary").first.click()
            assert t.locator("#candidates details[open] p").count()==3
            t.locator("#originalTitle").click()
            fit()
            t.locator("#originalTitle").click()
            pick("empty")
            metric("mean",panel["speed0"])
            assert selected()==0
            sums=one("augment_sum_panels",pr=pr)
            metric("sum",sums["original"])
            if int(panel["losses"]):
                pick("loss")
                assert selected()==int(panel["losses"])
                metric("mean",panel["only"])
                metric("sum",sums["only"])
            else:
                assert button("loss").is_disabled()
            pick("least")
            metric("mean",panel["minimum"])
            pick("total")
            metric("sum",sums["screen_min"])
            pick("all")
            assert selected()==16
            metric("mean",panel["all"])
            metric("sum",sums["all"])
            for mode,id in (("g","mean"),("t","sum")):
                t.locator("#"+mode).click()
                stats=t.evaluate("""id=>Array.from({length:17},(_,i)=>{
                  const s=document.getElementById("quota");
                  s.value=i;s.dispatchEvent(new Event("input"));
                  const m=document.getElementById(id);
                  return [Number(m.dataset.value),!m.classList.contains("refuse"),
                          Array.from(document.querySelectorAll("#candidates input:checked"),v=>v.value)];
                })""",id)
                for k,(speed,passed,ids) in enumerate(stats):
                    ref=curves.pop((pr,mode,k))
                    assert isclose(speed,float(ref["speed"]),rel_tol=1e-12),(pr,k,mode,speed,ref)
                    assert int(passed)==int(ref["passed"]) and set(ids)==set(filter(None,ref["ids"].split("|")))
                fit()
        assert not curves
        t.goto(uri+"#40941/13/g")
        t.wait_for_function('document.getElementById("which").value==="40941"')
        assert selected()==1 and "两种汇总" in t.locator("#verdict").text_content()
        t.goto(uri+"#999999/not-a-list")
        t.wait_for_function('document.getElementById("which").value==="11053"')
        assert selected()==1
        assert not remote and not errors,(remote,errors)
        b.close()
    print("Verified adjacent decisions, 578 minimum choices, 17 panels, manual input, deep links, light/dark and narrow layouts.")


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--file",type=Path,default=OUT)
    check(parser.parse_args().file)
