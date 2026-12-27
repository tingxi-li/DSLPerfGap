"""Compare the offline review page to all 4,896 decisions, 192 aggregates and all linked settings."""
from argparse import ArgumentParser
from collections import Counter
from math import isclose
from pathlib import Path
from playwright.sync_api import sync_playwright

from review_flow import OUT
from book import rows


BUDGETS=(("count",1.),("count",2.),("seconds",.25),("seconds",1.),("fraction",.25),("fraction",1.))
CLOCKS=("actual","replay")


def inspect_jobs(t):
    # Read every displayed and undisplayed order from the actual JS predicates.
    data=t.evaluate("""() => {
        const rows=[];
        for(const x of items) for(const [rule,tests] of Object.entries(x.trials)) {
          for(const [index,job] of tests.entries()) for(const clock of ["actual","replay"])
            for(let option=0;option<6;option++) {
              const r=outcome(x,job,clock,option);
              rows.push([x.id,String(index),rule,clock,option,r.seq.map(u=>u.index),
                [r.count,+r.found,+r.alarm,+r.over,+r.gate],r.charges,r.suite,r.status,r.speed]);
            }
        }
        return rows;
    }""")
    reference={(v["pr"],v["round"],v["policy"],v["method"],BUDGETS.index((v["kind"],float(v["limit"])))):v
               for v in rows("author_decisions") if v["method"] in CLOCKS}
    replay={u["pr"]:u for u in rows("neighbors_panels",primary=1)}
    assert len(reference)==len(data)==4896
    states={}
    for p,r,rule,clock,ix,order,flags,charge,suite,status,speed in data:
        key=(p,r,rule,clock,ix)
        d=reference.pop(key)
        assert order==[int(d[k]) for k in ("tests1","tests2")]
        assert flags==[int(d[k]) for k in ("tests","located","alarm","over","admitted")]
        assert isclose(charge,float(d["seconds"]),rel_tol=1e-12)
        assert isclose(suite,float(d["suite_seconds"]),rel_tol=1e-12)
        value=d["old_speed"] if clock=="actual" else replay[p]["old_speed0"]
        assert (not value and speed is None) or isclose(speed,float(value))
        label="hit" if flags[1] else "noise" if flags[2] else "miss" if int(d["harm"]) else "neutral"
        assert status==label
        states[key]=label
    assert not reference
    return states


def inspect_tables(t,statuses):
    records={(x["sample"],x["method"],BUDGETS.index((x["kind"],float(x["limit"]))),x["policy"]):x
             for x in rows("author_summary") if x["method"] in CLOCKS}
    assert len(records)==192
    n=0
    for label in ("later","framework"):
        t.locator("#panels button[data-id="+label+"]").click()
        for method in CLOCKS:
            t.locator("#methods button[data-id="+method+"]").click()
            for ix in range(6):
                t.select_option("#budget",str(ix))
                observed=t.locator("#grid tbody tr").evaluate_all("""
                    trs=>trs.map(tr=>[tr.querySelector("button").dataset.rule,
                       tr.querySelector("td.score").textContent,tr.querySelector("td:last-child").textContent,
                       Array.from(tr.querySelectorAll("button"),b=>[b.dataset.id,
                         Array.from(b.querySelectorAll("i"),icon=>icon.className)])])
                """)
                assert len(observed)==8
                for rule,hits,cost,cell in observed:
                    v=records.pop((label,method,ix,rule))
                    assert len(cell)==int(v["changes"])
                    assert abs(float(hits)-float(v["located"]))<=.00501
                    assert abs(float(cost)-float(v["seconds"]))<=.00501
                    for p,icons in cell:
                        for r,icon in enumerate(icons):
                            assert icon==statuses.pop((p,str(r),rule,method,ix))
                            n+=1
    assert not statuses and not records and n==4896


def inspect_deployments(t):
    primary={x["pr"]:x for x in rows("public_chain_ledger")}
    complete=t.evaluate('()=>JSON.parse($("payload").textContent).complete')
    settings=rows("consumer_settings" if complete else "published_deployments")
    assert len(primary)==17 and len(settings)==(624 if complete else 552)
    changes={x["pr"]:x for x in rows("consumer_changes")} if complete else None
    details=t.evaluate("""()=>items.map(i=>{
      select({pr:i.id},false);
      return [i.id,$("source").href,i.settings,$("model").querySelectorAll("tbody tr").length,
              document.querySelectorAll("details.probe").length,i.group,i.model,$("model").innerText];
    })""")
    assert len(details)==17
    for p,url,actual,n,m,group,status,caption in details:
        expected=Counter((s["model"],s["setting"],s["status"],float(s["pct"]) if s["pct"] else None)
                         for s in settings if s["pr"]==p)
        assert n==len(actual) and Counter(map(tuple,actual))==expected and m==6
        assert url==primary.pop(p)["url"] and "undefined" not in caption
        assert (status=="loss")==any(q[2]=="loss" for q in actual)
        if complete:
            z=changes[p]
            assert group==z["study"] and n==int(z["settings"])
            assert ("补充组" in caption)==(group!="original")
    assert not primary
    return len(settings)


def interact(t,uri):
    t.goto(uri+"#pr=72225&rule=small&method=replay&budget=5")
    t.wait_for_function("()=>state.pr==='72225' && state.rule==='small'")
    assert "72225" in t.inner_text("#selected") and t.input_value("#budget")=="5"
    assert t.locator('#methods [aria-pressed=true]').get_attribute("data-id")=="replay"
    t.locator('#panels [data-id=later]').click()
    button=t.locator('#grid button[data-rule=boundary][data-id="11053"]')
    button.focus()
    t.keyboard.press("Enter")
    assert "11053" in t.inner_text("#selected")
    assert t.locator("#grid button:focus").get_attribute("data-rule")=="boundary"
    assert "#pr=11053&rule=boundary&budget=5&method=replay" in t.url
    t.reload()
    assert "11053" in t.inner_text("#selected")
    assert t.locator("#grid [aria-pressed=true]").get_attribute("data-id")=="11053"
    t.locator("#notes summary").click()
    t.locator("#model details>summary").click()
    t.locator(".probe>summary").first.click()
    t.locator(".probe details summary").first.click()
    assert t.locator(".probe details pre").first.is_visible()
    assert t.locator("#deploy tr").count()>1
    for w in (1440,1024,769,720,414,375,320):
        t.set_viewport_size(dict(width=w,height=680))
        t.evaluate("document.fonts.ready")
        assert t.evaluate("document.documentElement.scrollWidth<=window.innerWidth"),w
    t.locator('#grid button[data-rule=path][data-id="46170"]').click()
    assert "46170" in t.inner_text("#selected")
    t.goto(uri+"#pr=no_such_id&rule=%3Cscript%3E&budget=-1&method=no")
    t.wait_for_function("()=>state.pr==='11053' && state.rule==='extremes' && state.budget===1")
    assert t.input_value("#budget")=="1"


def check(file):
    errors=[]
    remote=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(args=["--disable-gpu"])
        page=browser.new_page(offline=True)
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.on("request",lambda r:remote.append(r.url) if r.url.startswith("http") else None)
        uri=file.resolve().as_uri()
        page.goto(uri)
        page.evaluate("document.fonts.ready")
        decisions=inspect_jobs(page)
        inspect_tables(page,decisions)
        n=inspect_deployments(page)
        interact(page,uri)
        browser.close()
    assert not errors and not remote,(errors,remote)
    print(f"Passed 4,896 decisions and visual marks, 192 summary rows, {n} deployments, seven widths and offline navigation.")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--file",type=Path,default=OUT)
    check(parser.parse_args().file)
