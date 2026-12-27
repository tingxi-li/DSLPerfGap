"""Join the 1,533 input records to their screens and confirmations, then test offline."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

from book import ROOT, rows


def payload():
    src = {(v["url"], v["index"]): v for v in rows("workload_index", in_denominator=1)}
    grouped = defaultdict(list)
    fields = ("old_us", "new_us", "ratio", "lo", "hi", "delta")
    phases = {}
    for t in rows("rq1_points"):
        v = src.pop((t["url"], t["index"]))
        assert v["parameters"] == t["parameters"] and v["pr"] == t["pr"]
        assert phases.setdefault(t["url"], v["phase"]) == v["phase"]
        item = {k: t[k] for k in ("index", "label", "parameters", "joint")}
        item.update({k: float(t[k]) for k in ("delta", "ratio", "lo", "hi", "screen_ratio")})
        item["samples"] = [[float(v[f + r]) for f in fields] for r in "012"]
        grouped[t["url"]].append(item)
    assert not src
    result = []
    for t in rows("rq1_profiles"):
        g = grouped.pop(t["url"])
        assert len(g) == int(t["held"]) and sum(x["label"] == "loss" for x in g) == int(t["losses"])
        result.append({**t, "phase": phases[t["url"]], "points": g})
    assert not grouped and len(result) == len({v["pr"] for v in result}) == 125
    priority = lambda x: (not int(x["losses"]), not int(x["screen_mean_pass"]), x["frame"], int(x["pr"]))
    return sorted(result, key=priority)


def build(dest):
    template = Path(__file__).with_suffix(".html").read_text()
    data = json.dumps(payload(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    assert template.count("__PAYLOAD__") == 1
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(template.replace("__PAYLOAD__", data.replace("<", "\\u003c")))
    print("Offline explorer", dest, dest.stat().st_size, "bytes")


def test(path, preview):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as runner:
        browser = runner.chromium.launch(args=["--disable-gpu"])
        errors = []
        page = browser.new_page()
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.on("request", lambda req: errors.append(req.url) if not req.url.startswith("file:") else None)
        page.goto(path.resolve().as_uri())
        for width, height in [(1410, 1140), (390, 844)]:
            page.set_viewport_size({"width": width, "height": height})
            page.locator("#clear").click()
            assert "144679" in page.locator("#title").inner_text()
            assert page.locator("#body tr").count() == 16
            assert page.locator(".data.selected button").inner_text() == "#11"
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            if preview:
                page.screenshot(path=preview / f"rq-view-{width}.png", full_page=True)
            page.select_option("#sort", "index")
            page.locator("#body button").first.click()
            assert "输入 #1" in page.locator("#detail h3").inner_text()
            for mode, size in dict(loss=18, mean=7, gain=34, unknown=6, safe=101, extra=1, all=125).items():
                page.select_option("#filter", mode)
                assert len(page.locator("#changes .item").all()) == size
                if mode == "extra":
                    assert "#3465" in page.locator("#title").inner_text()
            page.locator("#query").fill("zzz-000")
            assert not page.locator("#card").is_visible()
            page.locator("#query").fill("#11053")
            assert page.locator("#changes .item").count() == 1
            assert page.locator("#card").is_visible()
            page.select_option("#sort", "delta")
            assert "67.045" in page.locator("#body tr").first.inner_text()
            page.locator("#clear").click()
        total = page.evaluate("""() => {
            let count=0;
            for (const b of document.querySelectorAll('.item')) {
                b.click();
                if(document.getElementById('card').textContent.includes('NaN')) throw new Error('non-finite');
                for(const t of document.querySelectorAll('#body button')){
                    t.click();
                    if(document.querySelectorAll('#detail tr').length!==4)throw new Error('missing phase');
                    count++;
                }
            }
            return count;
        }""")
        assert total == 1533 and not errors, errors
        browser.close()
    print("Tested 125 changes and all 1,533 detail views without a network.")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "work/rq-workloads.html")
    cli.add_argument("--preview", type=Path)
    cli.add_argument("--test", action="store_true")
    args = cli.parse_args()
    build(args.out)
    if args.test:
        test(args.out, args.preview)
