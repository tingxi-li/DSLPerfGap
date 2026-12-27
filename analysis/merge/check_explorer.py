"""Compare rendered results with offline tables and test remapping, export and layout."""
from argparse import ArgumentParser
import csv
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright
from explorer import COMPARE, FRAMES, LATER, OUT, FIXED, RULES, TABLES, STUDY, rows

MODES = FIXED+["uniform"]
SCRIPT = r"""
checks => checks.map(([sample,gain,cut,budget,floor])=>{
    const el = name=>document.getElementById(name)
    const change = el=>el.dispatchEvent(new Event("change"))
    if (sample!==el("sample").value){
      el("sample").value=sample
      change(el("sample"))
    }
    for(const [k,v] of Object.entries({gain,cut,budget})){
       el(k).value=String(v)
       if (el(k).value!==String(v))throw Error("no "+k+" "+v)
    }
    el("floor").checked=floor
    change(el("floor"))
    const count = Array.from(el("counters").querySelectorAll("b"),b=>b.textContent.split("/").map(x=>Number(x.replaceAll(",",""))))
    const strategies=Array.from(el("strategies").querySelectorAll("button"),b=>
        Array.from(b.children).slice(2).map(x=>Number(x.textContent.replaceAll(",",""))))
    return [count,strategies]
})
"""


def expectations():
    counts, sensitivities, strategies = {}, {}, {}
    for root in (TABLES, TABLES/"replication"):
        if not (root/"prs.csv").exists():
            continue
        for row in rows(root/"counts.csv"):
            counts[row["subset"]] = row
        for row in rows(root/"sensitivity.csv"):
            sensitivities[row["subset"], float(row["gain"]), float(row["slowdown"])] = row
        for x in rows(root/"policies.csv"):
            if x["unit"]=="queries":
                strategies[x["subset"],int(x["budget"]),x["policy"]] = x
    for x in rows(TABLES/"native_policies.csv"):
        if x["subset"] == "new" and x["unit"] == "queries":
            strategies["native",int(x["budget"]),x["policy"]] = x
    for x in rows(TABLES/"quick_summary.csv"):
        strategies[x["subset"],"quick",x["policy"]] = x
    return counts, sensitivities, strategies


def compare(page):
    counts, sensitivity, policies = expectations()
    names = page.locator("#sample option").evaluate_all("xs=>xs.map(x=>x.value)")
    checks = [(s,x,y,2,False) for s,x,y in sensitivity if s in names]
    checks += [(g,1.1,1.2,k,False) for g,k in dict.fromkeys((g,k) for g,k,j in policies)
               if g in names and k!=2 or g=="native" and k==2]
    checks += [(s,1.1,1.2,2,True) for s in names if s in counts]
    n, m = 0, 0
    for i in range(0,len(checks),24):
        part = checks[i:i+24]
        for args, result in zip(part, page.evaluate(SCRIPT,part), strict=True):
            s,x,y,k,t = args
            c, strategies = result
            if s in counts:
                assert c[0] == [int(counts[s][q]) for q in ("complete","attempted")], (args,c)
                if t:
                    assert c[2][0] == int(counts[s]["harm2"])
                else:
                    r = sensitivity[s,x,y]
                    assert c[2] == [int(r[q]) for q in ("harmful","accepted")], (args,c,r)
                n += 1
            if (x,y,t) != (1.1,1.2,False):
                continue
            modes = MODES+(["quick"] if k=="quick" else [])
            for mode, shown in zip(modes,strategies,strict=True):
                if (s,k,mode) not in policies:
                    continue
                z = policies[s,k,mode]
                for key, value in zip(("hit","located","miss","false","seconds"),shown,strict=True):
                    target=float(z[key])
                    assert isclose(value,target,abs_tol=.05001 if key=="seconds" else .005001), (args,mode,key,value,target)
                m += 1
    assert n >= 300 and m >= 230, (n,m)
    print("Matched",n,"sets of counts and",m,"policy rows")


SOURCE = r"""
([cells, gain, cut, floor])=>{
    const el = name=>document.getElementById(name)
    const set=(name,v)=>{
       if(name==="floor")el(name).checked=v
       else el(name).value=String(v)
       el(name).dispatchEvent(new Event("change"))
    }
    set("sample","released")
    set("gain",gain)
    set("cut",cut)
    set("floor",floor)
    return cells.map(([uid,i])=>{
       if(el('change').value!==uid)set('change',uid)
       el("casegrid").querySelector('button[data-i="'+i+'"]').click()
       return [el("tGate").textContent,el("gGate").textContent]
    })
}
"""


def compare_source(page):
    cases=rows(TABLES/"transport_cases.csv")
    cells=[("cohort-"+r["id"],r["index"]) for r in cases]
    trials={(r["id"],r["index"],r["run"]):r for r in rows(TABLES/"transport_runs.csv")}
    bound={(r["id"],r["index"]):r for r in rows(TABLES/"transport_bounds.csv")}
    dev={r["id"]:r["index"] for r in cases if int(r["dev"])}
    assert (len(cases),len(trials),len(dev))==(71,213,6)
    for gain,cut,floor in [(1.1,1.2,False),(1.1,1.2,True),(1.05,1.1,True),(2,1.5,False)]:
        for r,shown in zip(cases,page.evaluate(SOURCE,[cells,gain,cut,floor]),strict=True):
            i,j=r["id"],r["index"]
            for origin,status in zip(("task","git"),shown,strict=True):
                loss=all(float(trials[i,j,p][origin+"_lo"])>cut and
                    (not floor or float(trials[i,j,p][origin+"_delta_lo"])>2) for p in "12")
                passed=1/float(trials[i,dev[i],"0"][origin+"_ratio"])>=gain
                if (gain,cut,floor)==(1.1,1.2,False):
                    assert passed and int(r[origin+"_loss"])==int(loss and j!=dev[i])
                label="开发未放行" if not passed else "开发放行" if j==dev[i] else "确认回归" if loss else "未确认回归"
                assert status==label,(i,j,origin,status,label,gain,cut,floor)
    with TemporaryDirectory() as folder:
        with page.expect_download() as task:
            page.locator("#save").click()
        out=Path(folder)/"source.csv"
        task.value.save_as(out)
        with out.open(encoding="utf-8-sig") as f:
            pairs=list(csv.DictReader(f))
        assert all(None not in r and None not in r.values() for r in pairs)
        matched=[r for r in pairs if r["match_task_ratio"]]
        lookup={("cohort-"+r["id"],r["name"]):r for r in cases}
        assert len(matched)==len(trials)
        for row in matched:
            original=lookup[row["subject"],row["input"]]
            key=original["id"],original["index"]
            a=trials[(*key,row["round"])]
            for side in ("task","git"):
                for k in ("ratio","lo","hi","delta","delta_lo","old_us","new_us"):
                    assert float(row["match_"+side+"_"+k])==float(a[side+"_"+k])
            for s,field,k in [("before","equal","exact"),("after","equal","exact")]:
                assert row["match_"+s+"_"+field]==original[s+"_"+k]
            for k in ("lo","hi"):
                assert float(row["match_ratio_"+k])==float(bound[key]["transfer_"+k])
    print("Matched 71 inputs × 4 rules × 2 sources, 213 paired exports")


def compare_additions(page):
    names=page.locator("#sample option").evaluate_all("xs=>xs.map(x=>x.value)")
    later={}
    mapped={"released":"A","new":"A_new","history":"B","dispatch":"C","lineage":"D","replication":"F",
            "ggml":"I","ort":"J","aten":"K","lanes":"L","lm":"M","review":"review"}
    for k in LATER:
        if k not in names:
            continue
        mode="direct" if k=="ggml" else "graph"
        def choose(x):
            return (x.get("queries","all")=="all" and x.get("phase",mode)==mode and
                    x.get("gate","dev")==("anchor" if k=="ggml" else "dev"))
        gates=[x for x in rows(TABLES/(k+"_gates.csv")) if choose(x)]
        gate_count=sum(int(x.get("eligible",x["complete"])) for x in gates)
        valid=[x for x in gates if x["primary"]=="1"]
        n=len(valid)
        harmed=sum(int(x["harm"]) for x in valid)
        inputs=sum(int(x.get("harmful_inputs",x.get("harms"))) for x in valid)
        label="strategy" if k in ("ggml","ort") else "strategies"
        table=rows(TABLES/(k+"_"+label+".csv"))
        z=[x for x in table if x["unit"]=="queries" and x.get("phase",mode)==mode and
           x.get("gate","dev")=="dev"]
        assert len(z)==24*n
        for b in (1,2,3,5):
            (counts,items),=page.evaluate(SCRIPT,[[k,1.1,1.2,b,False]])
            assert counts==[[gate_count,LATER[k]],[n,gate_count],[harmed,n],[inputs,16*n]],(k,counts)
            for p,displayed in zip(MODES,items,strict=True):
                group=[v for v in z if int(v["budget"])==b and v["policy"]==p]
                for key,value in zip(("hit","located","miss","false","seconds"),displayed,strict=True):
                    target=sum(float(x[key]) for x in group)
                    assert isclose(value,target,abs_tol=.05001 if key=="seconds" else .005001),(k,p,key,value,target)
        later[k]=len(gates)
        for g in gates:
            page.locator("#change").select_option(k+"-"+g["pr"])
            assert page.locator("button.test").count()==17
            assert page.locator("#link").get_attribute("href").endswith("/pull/"+g["pr"])
    for args,result in zip([["new",1.1,1.2,2,False],["released",1.1,1.2,2,False]],[8,27]):
        page.evaluate(SCRIPT,[args])
        assert int(page.locator("#threshold").get_attribute("data-cost"))==result
    print("Matched later menus",later)
    if not (TABLES/"frontier_decisions.csv").exists():
        return
    assert set(later)==set(LATER) and "review" in names
    index={v:k for k,v in mapped.items()}
    checks=[]
    for z in rows(TABLES/"frontier_decisions.csv"):
        if z["subset"] in index:
            checks.append([index[z["subset"]],z["target"]=="plus2",int(z["budget"]),MODES.index(z["policy"])])
    values=page.evaluate(r"""data=>data.map(([s,f,b,p])=>{
        const el=name=>document.getElementById(name)
        el("sample").value=s
        el("budget").value=b
        el("floor").checked=f
        el("sample").dispatchEvent(new Event("change"))
        const row=document.querySelector('button[data-rank="'+p+'"]')
        row.click()
        return [Array.from(row.children).slice(2).map(x=>Number(x.textContent.replaceAll(",",""))),
           {...el("threshold").dataset}]
    })""",checks)
    matrix=[q for q in rows(TABLES/"frontier_decisions.csv") if q["subset"] in index]
    for q,(shown,line) in zip(matrix,values,strict=True):
        for k,v in zip(("hit","located","miss","false","seconds"),shown,strict=True):
            assert isclose(v,float(q[k]),abs_tol=.05001 if k=="seconds" else .005001),(k,v,q)
        for prop,label in [("best","deterministic"),("mixed","mixed"),("cost","cost_to_avoid_all")]:
            assert isclose(float(line[prop]),float(q[label]),abs_tol=1e-8),(prop,line,q)
    print("Matched",len(checks),"speed-only and query decision comparisons")


def compare_charge(page, folder=TABLES):
    if not (folder/"charge_summary.csv").is_file():
        assert page.locator("#goCost").is_hidden()
        return
    index = dict(FRAMES)
    complete = page.locator("#goCost").is_visible()
    if complete:
        index["review"] = "review"
    data = [z for z in rows(folder/"charge_summary.csv") if z["subset"] in index]
    lookup = {}
    for row in data:
        k = (index[row["subset"]],row["target"]=="plus2",row["unit"],float(row["budget"]),
             MODES.index(row["policy"]))
        lookup[k,RULES.index(row["rule"])] = [float(row[v]) for v in COMPARE+["uniform"]]
    queries = list(dict.fromkeys(k for k,j in lookup))
    page.locator("#reset").click()
    values = page.evaluate(r"""queries=>queries.map(([group,floor,unit,budget,plan])=>{
      const el=name=>document.getElementById(name)
      el("sample").value=group
      el("floor").checked=floor
      el("budget").value=unit==="queries"?budget:2
      el("deadline").value=unit==="queries"?"q":budget
      el("sample").dispatchEvent(new Event("change"))
      document.querySelector('button[data-rank="'+plan+'"]').click()
      if(el("cost").hidden)throw Error(group)
      return Array.from(el("fees").querySelectorAll("tbody tr"),x=>x.dataset.result.split(",").map(Number))
    })""",queries)
    for k, record in zip(queries,values,strict=True):
        assert len(record)==3
        for j,v in enumerate(record):
            for a,b in zip(v,lookup[k,j],strict=True):
                assert isclose(a,b,abs_tol=1e-8), (k,j,v,lookup[k,j])
    page.locator("#gain").select_option("1.25")
    assert page.locator("#cost").is_hidden()
    if complete:
        page.locator("#goCost").click()
        assert page.locator("#sample").input_value()=="review"
        assert page.locator("#deadline").input_value()=="0.25"
    else:
        page.locator("#gain").select_option("1.1")
    page.locator('button[data-rank="0"]').click()
    step=page.locator('button[data-step]').first
    step.click()
    assert page.locator('button[data-i][aria-pressed="true"]').get_attribute('data-i')==step.get_attribute('data-step')
    page.locator("#deadline").select_option("5")
    page.locator('button[data-rank="5"]').click()
    assert "概率" in page.locator("#steps").inner_text()
    page.locator("#reset").click()
    assert page.locator("#cost").is_hidden()
    print("Matched",len(lookup),"time and count limits including paid repeats")


def compare_evidence(page):
    """Exercise every selectable PR, including exclusions and both copies of the shared PR."""
    records={z["url"]:z for z in rows(STUDY/"accounts.csv")}
    claims={z["url"]:z for f in ("claims","review_claims") for z in rows(STUDY/(f+".csv"))}
    panels={z["url"]:z for z in rows(TABLES/"review_panels.csv")} if (TABLES/"review_panels.csv").is_file() else {}
    page.locator("#reset").click()
    observed=page.evaluate("""() => {
        const $=id=>document.getElementById(id)
        const show=(el,v)=>{el.value=v;el.dispatchEvent(new Event('change'))}
        const list=JSON.parse($("dataset").textContent)
        const view=[]
        $("evidence").open=true
        for(const group of new Set(list.map(v=>v.series))){
            show($("sample"),group)
            for(const pr of list.filter(p=>p.series===group)){
                show($("change"),pr.uid)
                const region=$("provenance")
                view.push([pr.uid,$("link").href,$("trail").textContent,region.querySelector("a").href,
                           region.querySelector("code").textContent,region.textContent])
            }
        }
        return view
    }""")
    seen=set()
    for uid,url,label,link,digest,txt in observed:
        q=records[url]
        c=claims[url]
        commit=q["api_commit"] if int(q["api_merged"]) else c["new"]
        assert link==url.split("/pull/")[0]+"/commit/"+commit
        assert ("GitHub 已合并" if int(q["api_merged"]) else "Git 已落地主线") in label
        assert digest==c["body_sha"] and c["note"] in txt and "账号组 "+q["account"] in txt
        assert ("另按公开测试评估" in txt)==(url in panels)
        if url in panels:
            assert panels[url]["inputs"]+" 个输入" in txt
        seen.add(url)
    assert len(seen)==len(observed)-1
    if len(observed)==175:
        assert seen==set(records)
    page.locator("#reset").click()
    page.set_viewport_size({"width":348,"height":816})
    assert page.evaluate("document.documentElement.scrollWidth")<=348
    page.locator("#evidence summary").click()
    page.set_viewport_size({"width":1240,"height":920})
    print("Verified upstream evidence for",len(seen),"PRs and",len(panels),"mapped panels")


def check_alarm_links(page,path):
    if not (TABLES/"change_index.csv").exists():
        return
    records=[t for t in rows(TABLES/"workload_index.csv") if t["in_denominator"]=="1" and t["alarm"]=="1"]
    assert len(records)==43
    for r in records:
        target=path.as_uri()+"#case~"+r["url"].removeprefix("https://github.com/")+"~"+r["index"]
        page.goto(target)
        page.wait_for_function("href=>document.getElementById('case-href').href===href",arg=target,timeout=2500)
        selected=page.locator("#casegrid button[aria-pressed=true]")
        assert selected.get_attribute("data-i")==r["index"]
        assert ("两轮确认" in selected.inner_text())==bool(int(r["confirmed"]))
        value=selected.locator(".screen").inner_text()
        assert abs(float(value)-float(r["ratio0"]))<=.000501
        assert page.locator("#link").evaluate("e=>e.href")==r["url"]
    page.goto(path.as_uri())
    print("verified",len(records),"per-input links across all admitted alerts")


def compare_widths(page):
    if not (TABLES/"width_bounds.csv").is_file():
        return
    box=page.locator("#coverage-detail")
    box.locator("summary").click()
    grid={(t["method"],int(t["k"]),t["rule"]):t for t in rows(TABLES/"width_bounds.csv")}
    ref={(t["method"],int(t["k"]),t["rule"]):t for t in rows(TABLES/"width_summary.csv")
         if t["scope"]=="later"}
    assert len(grid)==len(ref)==144
    for method in ("ordinary","joint","both"):
        page.locator("#width-method").select_option(method)
        records=page.locator("#width-bars button").evaluate_all("""buttons=>buttons.map(b=>{
            b.click()
            return [b.getAttribute("aria-pressed"), +document.getElementById("width-choice").value,
                    [...document.querySelectorAll("#width-comparison tr")].map(t=>
                       [t.dataset.rule,...[...t.cells].slice(1).map(c=>+c.textContent)]),
                    [...b.querySelectorAll("i")].map(i=>parseFloat(i.style.height)/20)]
        })""")
        assert len(records)==16
        for i,(selected,k,values,heights) in enumerate(records,1):
            assert k==i and selected=="true"
            assert len(values)==3
            for name,*vals in values:
                key=method,k,name
                for x,s in zip(vals,("missed","other_blocked","blocked","threshold","upper"),strict=True):
                    y=ref[key][s] if s in ref[key] else grid[key][s]
                    assert abs(x-float(y))<.000501,(key,x,y)
            for x,s in zip(heights,("visible","unselected"),strict=True):
                assert abs(x-float(ref[method,k,"mean"][s]))<.00005
    page.locator("#width-method").select_option("ordinary")
    page.locator("#width-choice").fill("2")
    assert "4.20" in page.locator("#width-readout").inner_text()
    for width in (320,350,416,600,1200):
        page.set_viewport_size({"width":width,"height":860})
        assert page.evaluate("document.documentElement.scrollWidth")<=width
        assert page.locator("#width-bars").evaluate("v=>v.scrollWidth<=v.clientWidth+1")
    box.locator("summary").click()
    print("verified 144 equal-input comparisons with caps")


def compare_aggregate(page):
    if not (TABLES/"retention_gates.csv").is_file():
        return
    page.locator("#reset").click()
    page.locator("#go-all").click()
    # All original measurements are present in a release build.
    expected=rows(TABLES/"retention_gates.csv")
    stats=rows(TABLES/"retention_summary.csv")
    page.locator("#agg-scope").select_option("inventory")
    for scope,group in {"inventory":"", "later":"", "A":"released", "B":"history", "C":"dispatch",
                        "D":"lineage","E":"native","F":"replication",**FRAMES}.items():
        page.locator("#agg-scope").select_option("sample" if group else "inventory" if scope=="inventory" else "review")
        if group:
            page.locator("#sample").select_option(group)
        rules=page.locator("#agg-rules button").evaluate_all(
            "xs=>Object.fromEntries(xs.map(b=>[b.dataset.gate,[...b.querySelectorAll('b')].map(z=>+z.textContent)]))")
        assert len(rules)==6
        for rule,values in rules.items():
            q,=[z for z in expected if z["scope"]==scope and z["rule"]==rule]
            assert values==[int(q[k]) for k in ("allowed","passed_loss","denied_other")],(scope,rule,values,q)
        data=page.locator("#agg-info").evaluate("n=>n.dataset")
        q,=[z for z in stats if z["scope"]==scope and z["method"]=="ordinary"]
        assert [data[k] for k in ("held","admitted","verified")]==[q[k] for k in ("held","prs","gate_supported")]
    page.locator("#agg-scope").select_option("inventory")
    page.locator("#agg-list").select_option("all")
    displayed=page.locator("#agg-values tr").evaluate_all(
        "xs=>xs.map(r=>[r.querySelector('button').dataset.subject,...[...r.cells].slice(1).map(z=>z.textContent)])")
    cases={p["uid"]:p["evidence"]["url"] for p in page.locator("#dataset").evaluate("t=>JSON.parse(t.textContent)")}
    records={q["url"]:q for q in rows(TABLES/"retention_changes.csv") if q["method"]=="ordinary"}
    assert len(records)==len(displayed)==125
    for uid,n,mean,total,worst,first,admit,risk in displayed:
        q=records.pop(cases[uid])
        assert q["held"]==n and (q["first_harm"]=="1")==(first=="是")
        assert (q["harm"]=="1")==(risk=="有") and (q["mean"]=="1")==(admit=="放行")
        for field,text in zip(("mean0","sum0","worst0"),(mean,total,worst)):
            assert abs(float(q[field])-float(text.rstrip("×").replace(",","")))<=.000501
    assert not records
    page.locator("#agg-list").select_option("miss")
    assert page.locator("#agg-values button").count()==7
    page.locator('[data-gate="sum"]').click()
    assert page.locator("#agg-values button").count()==10
    page.locator('[data-gate="mean_guard"]').click()
    assert page.locator("#agg-blank").is_visible() and page.locator("#agg-values button").count()==0
    page.locator("#agg-list").select_option("other")
    assert page.locator("#agg-values button").count()==16
    page.locator('[data-gate="mean"]').click()
    page.locator("#agg-list").select_option("miss")
    page.locator('button[data-subject="lanes-43354"]').click()
    assert page.locator("#change").input_value()=="lanes-43354"
    assert page.locator("#casegrid button[aria-pressed=true]").get_attribute("data-i")=="7"
    for width in (320,390,500,501,750,751,900,1240):
        page.set_viewport_size({"width":width,"height":820})
        assert page.evaluate("document.documentElement.scrollWidth")<=width
        assert page.locator("#agg-rules button").evaluate_all("xs=>xs.every(b=>b.scrollWidth<=b.clientWidth+1)")
    page.locator("#cut").select_option("1.5")
    page.locator("#floor").check()
    page.locator("#agg-scope").select_option("sample")
    # The optional absolute floor can only affect the loss test and no-alarm guard.
    counts=page.locator("#counters b").nth(2).inner_text().split("/")
    inside=page.locator('[data-gate="maximum"] b').all_text_contents()
    assert int(inside[1])<=int(counts[0]) and int(inside[0])<=int(counts[1])
    page.locator("#reset").click()
    assert not page.locator("#full-screen").evaluate("x=>x.open")
    print("Verified all six complete-screen gates, all 125 admitted records, selected input, and responsive layout")


def validate(path):
    errors, requests = [], []
    with sync_playwright() as pw:
        browser=pw.chromium.launch(args=["--disable-gpu","--disable-dev-shm-usage"])
        page=browser.new_page(viewport={"width":1240,"height":920},accept_downloads=True)
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.on("request",lambda r:requests.append(r.url))
        page.goto(path.as_uri())
        assert not errors, errors
        page.wait_for_selector("#counters b", timeout=3000)
        compare(page)
        compare_source(page)
        compare_additions(page)
        compare_charge(page)
        compare_evidence(page)
        compare_aggregate(page)
        compare_widths(page)
        check_alarm_links(page,path)
        page.locator("#reset").click()
        assert "20331" in page.locator("#detail").inner_text()
        assert "64.52%" in page.locator("#answer").inner_text()
        page.locator("#mix").fill("1000")
        assert "+11." in page.locator("#answer").inner_text()
        page.locator("#budget").select_option("quick")
        page.locator('button[data-rank="6"]').click()
        page.locator('button[data-uid="cohort-41"]').click()
        assert "定位回归" in page.locator("#meta").inner_text()
        with TemporaryDirectory() as folder:
            with page.expect_download() as task:
                page.locator("#save").click()
            out=Path(folder)/"tests.csv"
            task.value.save_as(out)
            with out.open(encoding="utf-8-sig") as f:
                lines=list(csv.DictReader(f))
            expected=[r for r in rows(TABLES/"pairs.csv") if r["series"]=="new"]
            assert len(lines)==len(expected)*3
            lookup={("cohort-"+r["id"],r["name"]):r for r in expected}
            for r in lines:
                pair=lookup[r["subject"], r["input"]]
                assert r["policy"]=="quick" and r["budget"]=="quick"
                assert float(pair["ratio"+r["round"]])==float(r["median_ratio"])
                assert len(r["body_sha256"])==64 and len(r["landing_sha"])==40
                assert r["github_merged"]=="1" and r["account_group"].isdigit()
                assert int(r["confirmed"])==int(pair["harmed"])
        page.locator("#sample").select_option("history")
        assert page.locator("#budget").input_value()=="2"
        page.locator("#change").select_option("history-1174")
        assert page.locator("#mixture").is_hidden()
        page.locator("#sample").select_option("check")
        page.locator("#gain").select_option("5")
        assert "空分母" in page.locator("#reading").inner_text()
        page.locator("#sample").select_option("native")
        page.locator("#gain").select_option("1.1")
        assert page.locator("#counters b").nth(1).text_content()=="3 / 5"
        page.locator("#reset").click()
        for width in (320,390,550,740,751,860,998,1120,1440):
            page.set_viewport_size({"width":width, "height":850})
            page.emulate_media(color_scheme="dark" if width%2==0 else "light")
            for sample in page.locator("#sample option").evaluate_all("xs=>xs.map(x=>x.value)"):
                page.locator("#sample").select_option(sample)
                assert page.evaluate("document.documentElement.scrollWidth") <= width, (width,sample)
                bad=page.locator(".method, .test, .metric").evaluate_all(
                    "xs=>xs.filter(x=>x.scrollWidth>x.clientWidth+1).map(x=>x.textContent.slice(0,45))")
                assert not bad, (width,sample,bad[:2])
        assert not errors,errors
        assert not [x for x in requests if x.startswith("http")], requests
        browser.close()
        print("Offline, all checks passed including 9 widths and", len(lines), "exported rows")


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("--input",type=Path, default=OUT)
    validate(cli.parse_args().input.resolve())
