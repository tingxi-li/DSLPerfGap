"""D4. Enumerate first-parent edits to one SGLang file between two operator snapshots."""

from .build import HERE
from .design import read
from .review_fix_source import ATTENTION,COMMITS,FILES,digest,git
from .stats import write_csv

FILE=HERE/"decode_history_sources.csv"
PATHS={"parent":COMMITS["parent"],"landed":COMMITS["landed"],
       "inkling":"324668d8d5b5cabc4024842a5d5f80f56061d116",
       "orientation":"5e64d2e18f2d5db8162d90c38eeb32ad6726f0a7",
       "fix":"552113fe296b50ec0855d2b2d4ac76287523f6c5",
       "issue":"da2ffad9445918c1eb549fcd4bf1b08cbcd13607",
       "prior":"a381ae1897263f39112ee406876969a39fa45f9b",
       "v1.0.0":"168f85b3a1d85935da845cef2dd7fdd777329db1",
       "v1.0.1":"48602b700b00aab999a28a1925c8012bec4c604a"}
HISTORY=tuple(PATHS)[:5]
GIST="ed6110327f5cfc54e3fc4932d9f0bb5088e56cee"
GIST_DIGEST="6f853cef653252dc54ab030390431476465c99fe74796ebccf8bb8d0fc453e69"


def ledger():
    def query(*args):
        return git("sglang",*args).strip()
    commits=query("log","--first-parent","--reverse","--format=%H",
                  PATHS["parent"]+".."+PATHS["v1.0.1"],"--",ATTENTION).splitlines()
    assert commits==[PATHS[k] for k in HISTORY[1:]]
    for key,h in PATHS.items():
        first=query("show","-s","--format=%P",h).split()[0]
        files={k:digest(git("sglang","show",h+":"+FILES[k])) for k in ("score","metadata","attention")}
        yield dict(name=key,sha=h,parent=first,time=query("show","-s","--format=%cI",h),
                   parent_file=digest(git("sglang","show",first+":"+ATTENTION)),**files)


def audit(z):
    assert {v["name"]:v["sha"] for v in z}==PATHS and len(z)==len(PATHS)
    q={v["name"]:v for v in z}
    for a,b in zip(HISTORY,HISTORY[1:]):
        assert q[a]["attention"]==q[b]["parent_file"]!=q[b]["attention"]
    for key,tag in (("issue","orientation"),("prior","orientation"),("v1.0.0","parent"),("v1.0.1","fix")):
        assert q[key]["attention"]==q[tag]["attention"]
    assert q["fix"]["parent"]==PATHS["prior"] and q["landed"]["parent"]==PATHS["parent"]
    for kind in ("metadata","score"):
        assert len({v[kind] for v in z})==1
    for v in read(HERE/"ship_ancestry.csv"):
        if v["pr"]=="47410":
            assert PATHS[v["tag"]]==v["oid"]
    pr={v["pr"]:v for v in read(HERE/"lineage.csv")}
    assert pr["56818"]["before"]==PATHS["prior"] and pr["56818"]["after"]==PATHS["fix"]
    return q


def check():
    values=list(ledger())
    assert values==read(FILE)
    return audit(values)


if __name__=="__main__":
    z=list(ledger())
    audit(z)
    assert not FILE.exists()
    write_csv(FILE,z)
