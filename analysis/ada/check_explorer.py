"""Check embedded values against CSV inputs. Optionally exercise the file in Chromium."""
from argparse import ArgumentParser
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .explore import build, data, ROOT, RESULTS
else:
    from explore import build, data, ROOT, RESULTS


def check(path, source, preview=False):
    template = path.read_text(encoding="utf-8")
    assert "%%" not in template and "<script src=" not in template and "<iframe" not in template
    payload = template.split('id="data" type="application/json">', 1)[1].split("</script>", 1)[0]
    expected = data(source, preview=preview)
    assert json.loads(payload) == expected
    with TemporaryDirectory() as tmp:
        fresh = Path(tmp) / "fresh.html"
        build(source, fresh, preview=preview)
        assert fresh.read_bytes() == path.read_bytes()
    print(len(expected["pairs"]), "held inputs,", len(expected["changes"]), "unique PRs,",
          len(expected["intervals"]), "transfer intervals")


def browser(path, preview=False):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as engine:
        browser = engine.chromium.launch(args=["--disable-gpu"])
        for width, height in ((1400, 1024), (390, 844)):
            errors, requests = [], []
            page = browser.new_page(viewport=dict(width=width, height=height), offline=True)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("request", lambda r: requests.append(r.url))
            page.set_default_timeout(5000)
            page.goto(path.resolve().as_uri())
            page.evaluate("document.fonts.ready")
            assert len(requests) == 1 and requests[0].startswith("file:")
            assert not errors, errors
            def fits():
                assert page.evaluate("document.documentElement.scrollWidth") == width
            fits()
            assert page.locator("#counts .big").first.text_content() == "1,507"
            page.click('[data-cell="loss/gain"]')
            assert page.locator("#rows tbody tr").count() == 4
            assert page.locator("#details").get_by_text("TensorRT-LLM #6818").count() == 1
            page.select_option("#round", "1")
            page.click("#zoom")
            assert page.locator("#plot circle.pt").count() == 4
            assert page.locator("#plot circle.pt").first.evaluate("e => getComputedStyle(e).fill") == "rgb(119, 63, 158)"
            with page.expect_download() as download:
                page.click("#csv")
            records = list(csv.DictReader(io.StringIO(download.value.path().read_text(encoding="utf-8-sig"))))
            assert len(records) == 4 and {r["ada_label"] for r in records} == {"gain"}
            if not preview:
                for r in records:
                    assert r["gpu" + r["gpu"] + "_label"] == r["ada_label"]
                    for g in range(4):
                        for h in (1, 2):
                            lo, ratio, hi = (float(r[f"gpu{g}_{k}{h}"]) for k in ("lo", "ratio", "hi"))
                            assert 0 < lo <= ratio <= hi
                page.click("#boardDetail summary")
                assert page.locator("#boardDetail tbody tr").count() == 4
                assert page.locator("#boardDetail tbody small").count() == 8
                assert "首次" in page.locator("#boardDetail").inner_text()
                assert page.evaluate("endpoint(1.200000078125002)") == "1.200000078"
                page.select_option("#repeatFilter", "vary")
                with page.expect_download() as download:
                    page.click("#csv")
                diff = list(csv.DictReader(io.StringIO(download.value.path().read_text(encoding="utf-8-sig"))))
                assert diff and all(len({q[f"gpu{g}_label"] for g in range(4)}) > 1 for q in diff)
                page.select_option("#repeatFilter", "partLoss")
                partial = [q for q in diff if any(q[f"gpu{g}_label"] == "loss" for g in range(4))]
                assert page.locator("#rows button").count() == len(partial)
                for line in page.locator("#rows button").all():
                    line.click()
                    assert page.locator("#edgeCSV").is_visible()
                    assert page.locator("#boardDetail .above").count() == 8
                    assert page.locator("#details .scroller").evaluate_all(
                        "nodes => nodes.every(n => n.scrollWidth <= n.clientWidth + 1)")
                    with page.expect_download() as download:
                        page.click("#edgeCSV")
                    blocks = list(csv.DictReader(io.StringIO(download.value.path().read_text(encoding="utf-8-sig"))))
                    assert len(blocks) == len({q["monitor"] for q in blocks}) == 8
                    assert all(q["foreign_compute"] == "0" for q in blocks)
                    assert all((float(q["lo"]) > 1.2) == (int(q["above"]) >= 21) for q in blocks)
                    assert f'#{blocks[0]["pr"]}' in page.locator("#details h2").inner_text()
                fits()
                page.select_option("#repeatFilter", "loss4")
                assert page.evaluate('state.view.length>0 && state.view.every(p=>p.replays.every(t=>t[0]==="loss"))')
                page.select_option("#repeatFilter", "reverse")
                assert page.evaluate('state.view.every(p=>p.replays.every(t=>'
                                     '(t[0]==="loss" && p.state[0]==="gain") || (t[0]==="gain" && p.state[0]==="loss")))')
                page.click("#reset")
                assert page.locator("#repeatFilter").input_value() == ""
                page.click('[data-cell="loss/gain"]')
                fits()
            page.click("#clear")
            page.fill("#find", "#2752")
            page.locator("#rows button").first.click()
            assert "#2752" in page.locator("#details").inner_text()
            page.fill("#find", "no-matching-identifier")
            assert not page.locator("#plot circle.pt").count()
            page.click("#reset")
            page.select_option("#scope", "all")
            page.click('[data-cell="excluded"]')
            assert "154" in page.locator("#listTitle").text_content()
            page.click("#next")
            assert page.locator("#rows tbody tr").count() == 150
            page.click('[data-tab="changes"]')
            fits()
            page.select_option("#prFilter", "all")
            assert page.locator("#prs tbody tr").count() == 174
            page.locator("#prs button").first.click()
            assert page.locator("#main").is_visible()
            page.click('[data-tab="alerts"]')
            fits()
            assert page.locator("#alertRows button").count() == 10
            assert page.locator("#alertStats .big").first.inner_text().replace(" ", "") == "1/14"
            checked = page.evaluate("""() => {
                let count=0;
                for (const t of D.alarms.filter(x=>x.rule.startsWith("item_"))) {
                    const cap=Number(t.rule.split("_")[1]);
                    const row=alertsAt([t.cohort,t.screen,t.validation],cap)[t.unit];
                    for (const [k,v] of Object.entries(row))
                        if (v !== Number(t[k])) throw new Error(JSON.stringify([t,k,v]));
                    count++;
                }
                return count;
            }""")
            assert checked == 96 or (preview and not checked)
            with page.expect_download() as download:
                page.click("#alertCSV")
            missed = list(csv.DictReader(io.StringIO(download.value.path().read_text(encoding="utf-8-sig"))))
            assert len(missed) == 10 and sum(x["pr_alarm"] == "0" for x in missed) == 4
            page.select_option("#alertPlan", "frozen_ada_ada")
            assert page.locator("#alertCSV").is_disabled()
            page.select_option("#alertKind", "other")
            assert page.locator("#alertRows button").count() == 4
            page.click('[data-cap="0"]')
            assert page.locator("#alertCap").input_value() == "0%"
            page.click("#alertReset")
            target = page.locator("#alertRows button").first
            title = target.text_content()
            target.click()
            assert page.locator("#main").is_visible() and title in page.locator("#details").inner_text()
            page.click('[data-tab="matched"]')
            fits()
            assert page.locator("#pairCounts .big").all_text_contents() == ["2,084", "17", "26", "14"]
            assert page.locator("#pairRows tbody tr").count() == 29
            page.select_option("#pairShow", "right")
            assert page.locator("#pairRows tbody tr").count() == 12
            with page.expect_download() as downloaded:
                page.click("#pairCSV")
            selected = list(csv.DictReader(io.StringIO(downloaded.value.path().read_text(encoding="utf-8-sig"))))
            assert len(selected) == 12 and {v["pr"] for v in selected} == {"3510"}
            page.select_option("#pairMetric", "stable")
            page.fill("#pairFind", "3510 prefix")
            assert page.locator("#pairRows tbody tr").count() == 9
            page.click("#pairReset")
            page.select_option("#pairMetric", "sensitive")
            page.select_option("#pairShow", "opposite")
            assert page.locator("#pairRows tbody tr").count() == 5
            page.select_option("#pairShow", "all")
            page.select_option("#pairScope", "common")
            assert page.locator("#pairCounts .big").first.text_content() == "2,867"
            page.click("#pairNext")
            assert page.locator("#pairRows tbody tr").count() == 160
            page.click("#pairReset")
            page.locator("#pairRows [data-alarm]").first.click()
            assert "3510" in page.locator("#details").inner_text()
            page.click('[data-tab="neighbors"]')
            fits()
            assert page.locator("#editCounts .big").all_text_contents() == ["2,284", "57", "102", "57"]
            page.click("#editNext")
            assert page.locator("#editRows button").count() > 60
            page.select_option("#editScope", "pass")
            assert page.locator("#editCounts .big").all_text_contents() == ["2,058", "42", "50", "42"]
            page.click("#editReset")
            page.select_option("#editKind", "unit")
            page.select_option("#editMetric", "reversal")
            assert page.locator("#editRows button").count() == 10
            page.select_option("#editDevice", "both")
            assert page.locator("#editRows button").count() == 8
            page.fill("#editFind", "77098 m=1024")
            assert page.locator("#editRows button").count() == 6
            page.fill("#editFind", "77098 m=1024 n=40960")
            assert page.locator("#editRows button").count() == 2
            page.locator("#editRows button").first.click()
            fits()
            assert "0.842" in page.locator("#editInspect").inner_text()
            with page.expect_download() as downloaded:
                page.click("#editCSV")
            edits = list(csv.DictReader(io.StringIO(downloaded.value.path().read_text(encoding="utf-8-sig"))))
            assert len(edits) == 2 and sorted(int(r["after"]) for r in edits) == [40959, 40961]
            assert all(r["ada_reversal"] == r["a100_reversal"] == "1" for r in edits)
            page.select_option("#editMetric", "all")
            assert page.locator("#editDevice").is_disabled()
            page.fill("#editFind", "no-such-dimension")
            assert page.locator("#editCSV").is_disabled()
            page.click('[data-tab="transfer"]')
            fits()
            assert page.locator("#rq tbody tr").count() == 11
            page.click('[data-case="goai"]')
            assert page.locator("#caseDetail tbody").first.get_by_text("不适用", exact=True).count() == 10
            page.click('[data-case="luminal"]')
            page.select_option("#mode", "immediate")
            assert page.locator("#caseDetail tbody").first.locator("tr").count() == 4
            page.click('[data-tab="models"]')
            fits()
            if page.locator("#modelRows button").count():
                assert page.locator("#modelRows button").count() == 269
                page.select_option("#modelFilter", "opposite")
                assert page.locator("#modelRows button").count() == 1
                assert "resnet" in page.locator("#modelDetail").inner_text()
                assert "0.896" in page.locator("#modelDetail").inner_text()
                with page.expect_download() as downloaded:
                    page.click("#modelCSV")
                cells = list(csv.DictReader(io.StringIO(downloaded.value.path().read_text(encoding="utf-8-sig"))))
                assert len(cells) == 1 and cells[0]["pr"] == "1112" and cells[0]["batch"] == "16"
                page.click("#modelReset")
                page.fill("#modelFind", "batch=128")
                page.locator("#modelRows button").first.click()
                assert "batch=128" in page.locator("#modelDetail").inner_text()
                page.click("#modelReset")
                if not preview or page.evaluate("D.models.length") == 595:
                    page.select_option("#modelPanel", "later_models")
                    assert page.locator("#modelRows button").count() == 232
                    assert "24 处调用中替换 24 处" in page.locator("#modelDetail").inner_text()
                    page.select_option("#modelFilter", "unavailable")
                    assert page.locator("#modelRows button").count() == 19
                    assert "99 KiB" in page.locator("#modelDetail").inner_text()
                    page.select_option("#modelFilter", "all")
                    assert page.locator("#modelRows button").count() == 314
            page.click('[data-tab="coverage"]')
            fits()
            assert page.locator("#hardware tbody tr").count() == 4
            if page.evaluate("D.clocks.length"):
                assert page.locator("#clockRows tbody tr").count() == page.evaluate("D.clocks.length")
                with page.expect_download() as download:
                    page.click("#clockCSV")
                clocks = list(csv.DictReader(io.StringIO(download.value.path().read_text(encoding="utf-8-sig"))))
                assert clocks == page.evaluate("D.clocks")
                assert all(q["tag"] != q["replacement"] for q in clocks)
                if not preview:
                    assert {"kv_history/q3", "fw_dispatch/38602"} <= {
                        q["panel"] for q in clocks if q["reason"] == "memory_clock_in_process"}
            if not preview:
                assert page.locator("#panels tbody tr").count() == 12
                page.select_option("#panelScope", "primary")
                page.click('[data-panel="segments"]')
                assert "FBGEMM Segments" in page.locator("#panelDetail").inner_text()
            page.click('[data-tab="isolation"]')
            fits()
            if not preview or page.evaluate("D.isolation.links.length"):
                assert page.locator("#hostCounts .big").all_text_contents()[:3] == ["7", "21", "26"]
                assert page.locator("#hostRows button").count() == 28
                page.select_option("#hostWindow", "2")
                assert page.locator("#hostRows button").count() == 19
                page.select_option("#hostGPU", "0")
                assert page.locator("#hostRows button").count() == 1
                assert "6,951" in page.locator("#hostDetail").inner_text()
                with page.expect_download() as download:
                    page.click("#hostCSV")
                files = list(csv.DictReader(io.StringIO(download.value.path().read_text(encoding="utf-8-sig"))))
                assert len(files) == 1 and files[0]["path"] == "merge/warper/q25_3-1.jsonl.gz"
                assert int(files[0]["replacement_start_ns"]) > int(files[0]["end_ns"])
                page.select_option("#hostReason", "host_overlap")
                assert page.locator("#hostCSV").is_disabled()
                page.click("#hostReset")
                page.locator("#hostRows button").last.click()
                assert "history/host-overlap" in page.locator("#hostDetail").inner_text()
                fits()
            assert not errors, errors
            assert len(requests) == 1
            print("Chromium", width, "px, offline, interactions and export checked")
            page.close()
        browser.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=ROOT / "work/ada-675.html")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--browser", action="store_true")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions")
    check(args.file, args.results, args.preview)
    if args.browser:
        browser(args.file, args.preview)

