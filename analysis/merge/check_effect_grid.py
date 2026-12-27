"""Browser verification for grid filters, off-path rows and both model cohorts."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from math import isclose

from effect_grid import collect_grid, FLAGS
from impact import NAMES

CONTROLS = """
opts=>{
 const [series,pr,gate,floor,mode,where]=opts
 const e=id=>document.getElementById(id)
 for (const [id,val] of Object.entries({series,"which-pr":pr,"which-gate":gate,"which-floor":floor,compare:mode,where})){
   if(e(id).value!==val){
     e(id).value=val
     if(e(id).value!==val)throw Error("missing option "+id+" "+val)
     e(id).dispatchEvent(new Event("change"))
   }
 }
 const values={}
 for(const b of document.querySelectorAll("#map [data-choice]")){
   const k=b.getAttribute("data-choice")
   values[k]=[b.title,b.disabled,b.firstElementChild?.innerText??b.innerText.split(" ").at(-1)]
 }
 return values
}
"""
READ = """
()=>{
 const out=[]
 const e=id=>document.getElementById(id)
 while(true){
   for(let i=0;i<document.querySelectorAll("#cross-data button").length;i++){
     const row=document.querySelectorAll("#cross-data button")[i]
     row.click()
     const selected=document.querySelector("#cross-data tr.selected")
     out.push([location.hash.split("~").at(-1),selected.querySelector("small").innerText,
       Array.from(selected.cells).slice(2,5).map(x=>x.innerText),
       e("picked-link").href,e("picked-scope").innerText,e("more-positions").hidden,
       Array.from(e("picked-numbers").querySelectorAll("tbody tr"),r=>Array.from(r.cells,c=>c.innerText))])
   }
   if(e("paging").hidden ||e("next-rows").disabled)break
   e("next-rows").click()
 }
 return out
}
"""


def count_grid(page,group,series,pr,gate,floor,mode,where="all"):
    vals=page.evaluate(CONTROLS,[series,pr,gate,floor,mode,where])
    row,col=mode.split("-")
    if row=="local" and floor=="floor":
        row="local2"
    chosen=[x for x in group if (x["pr"]==pr or pr=="all") and
            (gate in ("all",x["gate"]) or (gate=="entered" and x["gate"]!="below"))]
    if where!="all":
        chosen=[x for x in chosen if x["active"]>0 and (x["active"]==1)==(where=="one")]
    held=[x for x in chosen if x["status"]=="eligible"]
    data={}
    for item,(descr,disabled,shown) in vals.items():
        if item in ("eligible","invalid","unstable","bypass"):
            z=[x for x in chosen if x["status"]==item]
        elif item in FLAGS:
            name=("floor_" if floor=="floor" else "")+item
            z=[x for x in held if x[name]=="1"]
        else:
            a,b=item.split("_")
            z=[x for x in held if x[row]==a and x[col]==b]
        assert int(shown)==len(z) and disabled==bool(not z),(item,shown,len(z))
        assert descr==f'{len(z)} 个设置，涉及 {len(set(x["url"] for x in z))} 个 PR'
        data[item]=z
    assert len(vals)==10+(16 if row=="one" else 12)
    return data


def export_group(page,chosen):
    with TemporaryDirectory() as folder:
        with page.expect_download() as pending:
            page.locator("#download-grid").click()
        dest=Path(folder)/"output.csv"
        pending.value.save_as(dest)
        with dest.open(encoding="utf-8-sig",newline="") as f:
            rows=list(csv.DictReader(f))
        lookup={t["case"]:t for t in chosen}
        for r in rows:
            expected=lookup.pop(r["case"])
            for k,val in expected.items():
                assert str(val)==r[k],(k,val,r[k])
            assert r["selected_floor"]==page.locator("#which-floor").input_value()
            assert r["panel"]==page.locator("#series").input_value()
            assert r["placement_filter"]==page.locator("#where").input_value()
            assert r["compare"]==page.locator("#compare").input_value()
            assert r["selection"]==page.locator("[data-choice][aria-pressed=true]").get_attribute("data-choice")
        assert not lookup


def check_values(page,selected):
    lookup={t["case"]:t for t in selected}
    def parse(v):
        return float(v.removesuffix("%").removesuffix(" 点").replace(",","").replace("−","-"))
    def match(v,target):
        assert isclose(parse(v),float(target),abs_tol=.005001),(v,target)
    for ident,workload,pct,url,context,hidden,shown in page.evaluate(READ):
        r=lookup.pop(ident)
        assert url==r["url"] and hidden==(r["series"]=="later") and "undefined" not in context
        assert r["input"]==workload
        names=["local","one","full"]
        for k,val in zip(names,pct,strict=True):
            match(val,100*(float(r[k+"_ratio"])-1))
        keys=names+["extra"] if r["sites"]>1 else names[:2]
        for k,v in zip(keys,shown,strict=True):
            match(v[2],r["extra_us" if k=="extra" else k+"_delta"])
            match(v[3],r["extra_pp"] if k=="extra" else 100*(float(r[k+"_ratio"])-1))
            for a,key in zip(v[4].split(" 至 "),("lo","hi"),strict=True):
                n=float(r[k+"_"+key])
                match(a,n if k=="extra" else 100*(n-1))
    assert not lookup


def verify_grid(page,entries,tables,partial,deep,late=None):
    grid=collect_grid(entries,NAMES,tables,late,not partial)
    assert page.evaluate('JSON.parse(document.getElementById("gridset").textContent)')==grid
    page.locator("#view-grid").click()
    page.set_viewport_size({"width":1120,"height":870})
    n=0
    for series in ("distinct","released","first","later"):
        group=[x for x in grid if x["series"]==("later" if series=="later" else "first")]
        if series in ("distinct","released"):
            group=[x for x in group if x["pr"]!="4733" and x["study"]!=(
                    "attention_scope" if series=="distinct" else "kv_history")]
            if not partial:
                assert len(group)==227 and len(set(x["pr"] for x in group))==12
        for where in ("one","many"):
            vals=count_grid(page,group,series,"all","all","primary","one-full",where)
            n+=len(vals)
            if series=="distinct" and where=="many" and not partial:
                assert len(vals["eligible"])==178 and len(vals["accumulated"])==52
        for pr in ["all",*sorted(set(x["pr"] for x in group))]:
            for gate in ["all","below","entered","pass","harm"] if pr=="all" or deep else ["all"]:
                for floor in ("primary","floor"):
                    for mode in ("local-full","local-one","one-full"):
                        stats=count_grid(page,group,series,pr,gate,floor,mode)
                        n+=len(stats)
        stats=count_grid(page,group,series,"all","all","primary","local-full")
        if series in ("distinct","released"):
            continue
        for status in ("eligible","invalid","unstable","bypass"):
            if not stats[status]:
                continue
            page.locator("#reset-group").click()
            if status!="eligible":
                page.locator(f'[data-choice="{status}"]').click()
            check_values(page,stats[status])
        page.locator("#reset-group").click()
        first=page.locator("#transitions button:not(:disabled)").first
        key=first.get_attribute("data-choice")
        first.click()
        picked=stats[key]
        assert picked
        export_group(page,picked)
        prior=page.url
        title=page.locator("#picked-title").inner_text()
        page.reload()
        assert page.url==prior and page.locator("#picked-title").inner_text()==title
        assert page.locator("[data-choice][aria-pressed=true]").get_attribute("data-choice")==key
        if series=="first":
            address=page.url.split("~")[-1]
            page.locator("#more-positions").click()
            assert page.locator("#setting").input_value()==address
            assert page.locator("#position-study").is_visible()
            page.locator("#view-grid").click()
        page.locator("#reset-group").click()
        for width in (320,365,390,428,531,601,740,851,1100):
            page.set_viewport_size({"width":width,"height":900})
            page.emulate_media(color_scheme="light" if width%2==0 else "dark")
            for stage in ("local-full","one-full"):
                page.locator("#compare").select_option(stage)
                assert page.evaluate("document.documentElement.scrollWidth")<=width,(series,width)
                issues=page.locator("#transitions button,#transitions th,#picked-title,#gate-filter button").evaluate_all(
                    "xs=>xs.filter(x=>x.scrollWidth>x.clientWidth+1).map(x=>x.innerText)")
                assert not issues,(series,width,issues)
    page.locator("#view-pos").click()
    assert page.locator("#position-study").is_visible()
    print(n,"grid counts checked and",len(grid),"setting details verified")
