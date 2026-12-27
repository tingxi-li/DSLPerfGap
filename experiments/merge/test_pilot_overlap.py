from unittest import TestCase
from .pilot_overlap import answer, identity, subsets


class DeletionTest(TestCase):
    def test_names(self):
        a=identity("https://github.com/PyTorch/ao/pull/1")
        b=identity("https://github.com/pytorch/pytorch/pull/1")
        self.assertEqual(a[0],b[0])
        self.assertNotEqual(a[:2],b[:2])
        self.assertEqual(a,identity("https://github.com/pytorch/AO/pull/1/"))
        with self.assertRaises(AssertionError):
            identity("https://github.com/pytorch/ao/issues/1")

    def test_scope(self):
        def tag(url,old,repo,owner,a):
            return dict(url=url,repository=url,example=0,pilot=old,pilot_repo=repo,pilot_owner=owner,
                        extraction=a)
        data=[tag("A",1,1,1,1),tag("B",0,1,1,0),tag("C",0,0,1,0),tag("D",0,0,0,0),
              tag("E",0,0,0,1)]
        lists={(k,d):[t["url"] for t in group] for k,d,group in subsets(data)}
        self.assertEqual(lists["no_pilot",""],["B","C","D","E"])
        self.assertEqual(lists["no_pilot_repo",""],["C","D","E"])
        self.assertEqual(lists["git_new_repo",""],["C","D"])
        self.assertEqual(lists["git_new_repo","D"],["C"])
        self.assertEqual(lists["git_new_owner",""],["D"])

    def test_workload_bound(self):
        x=dict(url="X",account=0,repository="Repo",eligible=1,admitted=1,confirmed=1,
               plus2=1,joint=1,joint2=0)
        cell=dict(url="X",confirmed="1",plus2="1",joint="1",joint2="0")
        r=answer([cell,cell],"all","",[x])
        self.assertEqual((r["confirmed"],r["losses"],r["joint"],r["joint2"]),(1,2,1,0))
        with self.assertRaises(AssertionError):
            answer([{**cell,"joint2":"1"}],"all","",[x])
