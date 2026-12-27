from unittest import TestCase

from .identity import classes


class Canonical(TestCase):
    def test_name(self):
        a,b,c,d,e=[("g",i,j) for i,j in [(1,1),(1,2),(1,3),(2,1),(1,4)]]
        x={a:{"z":[0,1],"name":"a"},b:{"name":"b","z":[0,1]},c:{"z":[1,0]},
           d:{"z":[0,1]},e:{"z":[False,1]}}
        cells={k:{"dev":int(k==b)} for k in x}
        self.assertEqual(list(classes(cells,x)),[([a,b],[b]),([c],[c]),([e],[e]),([d],[d])])
        self.assertIn("name",x[a])

    def test_options(self):
        a,b=("f",2,0),("f",2,3)
        inputs={a:{"x":[0,1]},b:{"x":[0,1]}}
        self.assertEqual(list(classes(dict.fromkeys([b,a],{"dev":"0"}),inputs)),[([a,b],[a,b])])
