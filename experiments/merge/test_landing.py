import unittest

from .landing import CUTOFF,REPOS,check,check_candidate,groups,load,qualify


class Ancestry(unittest.TestCase):
    def test_ordinals(self):
        src=dict(repo=REPOS["K"],landed="2024-01-01T00:00:00Z")
        first=dict(repo=src["repo"],tag="v1.1.0",published=src["landed"],draft=0,pre=0)
        second=dict(first,tag="v1.0.2")
        third=dict(second,tag="v1.0.0",published="2024-01-02T00:00:00Z")
        other=[dict(first,**update) for update in (dict(tag="v1.1.1-rc"),
               dict(repo=REPOS["J"]),dict(pre=1),dict(draft=1),
               dict(published=CUTOFF),dict(published="2023-12-31T23:59:59Z"))]
        self.assertEqual(qualify(src,other+[third,first,second]),[second,first,third])

    def test_outcomes(self):
        table=list(check(load()))
        self.assertEqual(len(table),52)
        row,=[v for v in table if v["pr"]=="11053"]
        self.assertEqual((row["tag"],row["same_new"],row["contains_fix"],row["same_fix"]),
                         ("v1.12.0",0,1,1))
        for t in table:
            t.update(admitted=1,harm=0,plus2=0)
        summary={(v["sample"],v["condition"]):v for v in groups(table)}
        self.assertEqual(summary["releases","attempt"]["selected"],43)
        self.assertEqual(summary["releases","attempt"]["same_new"],22)
        self.assertEqual(summary["I","attempt"]["same_new"],9)
        self.assertEqual(summary["I","attempt"]["consistent"],8)

    def test_dropped_ancestry_rows(self):
        d=load()
        z=d["sources"][0]
        e=[x for x in d["candidates"] if x["url"]==z["url"]]
        self.assertGreater(len(e),1)
        for tampered in (e[1:],e[:-1],e[::-1],e+[e[-1]],[dict(e[0],contains="1")]+e[1:]):
            with self.assertRaises(AssertionError):
                check_candidate(z,tampered,d["releases"],[])
        b=next(x for x in d["sources"] if x["frame"]=="I")
        t=next(r for r in d["candidates"] if r["url"]==b["url"])
        for v in (dict(t,distance=100000),dict(t,oid="0"*40),dict(t,contains="0")):
            with self.assertRaises(AssertionError):
                check_candidate(b,[v],[],d["builds"])
