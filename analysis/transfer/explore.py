"""Build a self-contained RQ2 explorer. Only the optional smoke test needs Chromium."""
from argparse import ArgumentParser
from collections import Counter
import csv
import json
from pathlib import Path

from charts import ROOT, HERE, EXPERIMENT, NAMES, SHORT, KEYS, table

OUT = ROOT/"work"/"rq2-transfer.html"
ENDPOINTS = ("native_A", "native_B", "native_I", "old_BA", "new_BA", "delta_A", "delta_B",
             "recover_A", "recover_B", "recover_A_us", "recover_B_us", "Q", "wide_A", "wide_B", "wide_I",
             "pack4_B", "pack1_B", "pad4_B", "guard_cost", "forced_B", "sham_B", "idle_B")
DECISIONS = ("native_prediction", "reversal", "component", "native_direction", "specificity", "packing",
             "guard_removed", "native_A_gain", "native_A_loss", "native_B_gain", "native_B_loss")
ORDERS = ("joint", "sign", "ordinary")
SCOPES = ("evict", "immediate")


def interval(row, key):
    return [float(row[key+s]) for s in ("","_lo","_hi")]


def data():
    roles = {r["case"]:r for r in table("scope")}
    doc = {}
    for k in (*KEYS, "goai", "flash"):
        doc[k] = dict(roles[k], name=NAMES[k], tag=SHORT[k], configs={}, pairs={})
    with (EXPERIMENT/"pairs.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            doc[row["case"]]["pairs"][row["pair"]] = dict(a=row["a"], b=row["b"], scores={})
    for r in table("evidence"):
        p = doc[r["case"]]["pairs"][r["pair"]]
        assert (r["a"], r["b"], r["stable"]) == (p["a"],p["b"],"1")
        s = p["scores"].setdefault(r["scope"]+"/"+r["method"], {})
        if r["absolute"] == "0":
            s.update({x:interval(r, x) for x in ENDPOINTS if r[x]})
        s[r["absolute"]] = {x:r[x] for x in DECISIONS if r[x]}
        for i in "AB":
            s["endpoint_"+i] = r["endpoint_"+i]
    for k, d in doc.items():
        assert d["url"] == "https://github.com/"+d["repo"]+"/pull/"+d["pr"]
        for p in d["pairs"].values():
            assert len(p["scores"]) == 6
            for s in p["scores"].values():
                assert all(x in s for x in ("0","2","native_I","native_A","native_B","delta_A","delta_B"))
                assert (k=="goai") == ("Q" not in s)
    for t in table("alignment"):
        d = doc[t["case"]]["configs"].setdefault(t["index"], dict(
            m=int(t["m"]), l=int(t["length"]), size=int(t["extent"]), panel=t["panel"], probes={}))
        d[t["scope"]] = dict(effect=[float(t[x]) for x in ("ratio","lo","hi")],
                             state=t["native"], state2="parity" if t["native"]=="parity" else t["native2"], warp=t["uses_warp"], match=t["both"],
                             match2=t["both2"], delta=float(t["delta"]), split={})
    for t in table("settings"):
        d = doc[t["case"]]["configs"][t["index"]][t["scope"]]
        assert t["valid"]=="1" and interval(t,"new/base")==d["effect"]
        d["times"]={x[:-3]:float(y) for x,y in t.items() if y and x.endswith("_us") and "/" not in x}
    for t in table("guard_paths"):
        d=doc[t["case"]]["configs"][t["index"]][t["scope"]]
        d["force"]=[float(t[key]) for key in ("wide_over_landing", "wide_lo", "wide_hi")]
        assert d["match"]==t["dual"] and d["warp"]==t["uses_warp"]
    for t in table("effects"):
        if t["metric"]!="always/base" or t["unit"]!="I":
            continue
        pair=doc[t["case"]]["pairs"][t["key"]]
        for m in ORDERS:
            pair["scores"][t["scope"]+"/"+m]["always_I"]=[float(t[x]) for x in ("mean",m+"_lo",m+"_hi")]
    for t in table("steps"):
        if t["type"]=="setting" and t["step"] in ("narrow_us","pack_us","first_us","further_us","total_us"):
            o = doc[t["case"]]["configs"][t["key"]][t["scope"]]["split"]
            o[t["step"]] = {m:[float(t[x]) for x in ("mean",m+"_lo",m+"_hi")] for m in ORDERS}
    for name in ("visits","placement"):
        for t in table(name):
            probe = doc[t["case"]]["configs"][t["index"]]["probes"].setdefault(t["arm"],[])
            assert len(probe)+1 == int(t["process"])
            if name=="visits":
                probe.append([int(t["blocks"]), int(t["sms"]), float(t["entry"]), float(t["fill"])])
            else:
                probe.append([int(t["useful"]), int(t["sms"]), int(t["launched"])])
    for k, d in doc.items():
        for a in d["configs"].values():
            assert all(len(p)==2 for p in a["probes"].values())
            assert all(set(a[t]["times"]) >= {"old","aa","new"} for t in SCOPES)
            assert bool(a["probes"]) == (k!="goai")
        for p in d["pairs"].values():
            for prep in SCOPES:
                for j in "ab":
                    assert p["scores"][prep+"/joint"]["native_"+j.upper()] == d["configs"][p[j]][prep]["effect"]
    assert sum(len(d["configs"]) for d in doc.values())==171
    assert sum(len(d["pairs"]) for d in doc.values())==106
    for key, n in zip(("component","native_direction","native_prediction","reversal"),(8,7,5,2)):
        assert Counter(doc[k]["pairs"]["primary"]["scores"]["evict/joint"]["0"][key] for k in KEYS)["support"]==n
    return doc


def build(output=OUT):
    payload = json.dumps(data(),ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    html = (HERE/"explore.html").read_text()
    assert html.count("/*EMBEDDED_TABLES*/")==1
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(html.replace("/*EMBEDDED_TABLES*/", payload))
    print("Wrote offline explorer", output.name, output.stat().st_size)


def test(output=OUT, proof=None):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--no-sandbox","--disable-dev-shm-usage","--disable-gpu"])
        context = browser.new_context(offline=True, viewport={"width":1280,"height":960})
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: None if r.url.startswith("file:") else errors.append(r.url))
        page.goto(output.absolute().as_uri()+"#ort")
        assert page.locator("#case").input_value()=="ort"
        assert "反驳" in page.locator("#verdict").inner_text() and "0.757" in page.locator("#detail").inner_text()
        if proof:
            proof.mkdir(exist_ok=True,parents=True)
            page.screenshot(path=str(proof/"desktop.png"),full_page=True)
        page.select_option("#case","scx")
        assert "6.750" in page.locator("#breakdown").inner_text()
        page.select_option("#method","sign")
        page.select_option("#prep","immediate")
        page.check("#absolute")
        assert "敏感性" in page.locator("#status").inner_text()
        page.click("#reset")
        assert page.locator("#method").input_value()=="joint" and not page.is_checked("#absolute")
        assert page.evaluate("""() => {
          let n=0;
          for(const k of Object.keys(db)){
            choose(k);
            for (const [p,v] of Object.entries(db[k].pairs)){
              el('pair').value=p;
              for (const [mode,score] of Object.entries(v.scores)){
                [el('prep').value,el('method').value]=mode.split('/');
                for (const absolute of [0,2]){
                  el('absolute').checked=absolute===2;
                  render(false);
                  const match=document.querySelector('#detail').textContent;
                  if (!match.includes(f(score.native_I[0])) || !match.includes(f(score.native_B[0])) ||
                      (k!=='goai'&&!match.includes(f(score.Q[0]))) ||
                      /undefined|NaN|Infinity|null/.test(document.querySelector('main').textContent)) throw Error(k+'/'+p+'/'+mode);
                  n++;
                }
              }
            }
          }
          return n;
        }""") == 1272
        for width in (1280,768,375,320):
            page.set_viewport_size({"width":width,"height":880})
            for k in ("goai","ggml","ort","ferrum","foundry"):
                page.click("#reset")
                page.select_option("#case",k)
                assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth"),(width,k)
                if proof and width==375 and k=="ggml":
                    page.screenshot(path=str(proof/"mobile.png"))
        assert not errors, errors
        browser.close()
        print("Offline Chromium passed all 1,272 views and 20 responsive checks")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--test",action="store_true")
    cli.add_argument("--proof",type=Path)
    cli.add_argument("--out",type=Path,default=OUT)
    options=cli.parse_args()
    build(options.out)
    if options.test:
        test(options.out,options.proof)
