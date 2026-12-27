"""Separability, uncertainty, swapping levels and nested grid counts."""
import unittest

from .cross_design import GRID,VALID,read
from .cross_effects import ORDER,difference,squares


def table(values,width=0):
    out={}
    for corner,v in zip(ORDER,values,strict=True):
        out[corner]=dict(valid=1)
        for t in "012":
            for key,m in [("ratio",1),("low",1-width),("high",1+width)]:
                out[corner][key+t]=v*m
    return out


class CrossEffects(unittest.TestCase):
    def test_constant_factor(self):
        r=difference(table((1,2,3,6)))
        self.assertEqual(r["interaction_estimate"],1)
        self.assertEqual(r["departure"],0)
        self.assertEqual(r["opposite"],0)

    def test_swap_and_rescale(self):
        for scale in (1,2,17):
            orig=[1,2,2,1]
            for q in (orig,orig[::-1],[2,1,1,2]):
                actual=difference(table([scale*v for v in q]))
                self.assertEqual(actual["opposite_x"],1)
                self.assertEqual(actual["opposite_y"],1)
                self.assertEqual(actual["interaction_estimate"],.25 if q[0]==1 else 4)
                self.assertEqual(actual["departure"],1)

    def test_invalid_or_unresolved(self):
        records=table((1,2,2,1))
        records[0,0]["low1"]=.08
        self.assertEqual(difference(records)["departure"],1)
        records[0,0]["high1"]=8
        self.assertEqual(difference(records)["departure"],0)
        records[0,0]["valid"]="0"
        self.assertEqual(difference(records),dict(valid=0))

    def test_design(self):
        design=read(GRID)
        cells={(x["dataset"],int(x["index"])):dict(**x,valid=0,adjusted="invalid") for x in read(VALID)}
        faces=squares(design,cells)
        self.assertEqual(len(faces),89)
        self.assertEqual(len(squares(design+[dict(x,loss="copy-"+x["loss"]) for x in design],cells)),len(faces))
        for x in faces:
            self.assertNotIn("kv_vector",(x["x"],x["y"]))
            self.assertLess(x["x0"],x["x1"])
            self.assertLess(x["y0"],x["y1"])
            self.assertEqual(x["valid"],0)


if __name__=="__main__":
    unittest.main()
