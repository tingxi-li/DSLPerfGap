"""Transfer alignment, using tiny local fixtures only."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from .check_device_keys import aligned,template


class CrossBoardTest(unittest.TestCase):
    def setUp(self):
        stage=TemporaryDirectory()
        self.addCleanup(stage.cleanup)
        self.folder=Path(stage.name)
        self.keys=["fingerprint","pr","a100_valid","gh200_valid","rtx6000_ada_valid",
                   "a100_ratio1","gh200_ratio1","rtx6000_ada_ratio1"]
        self.lines=[["1"*64,"2","1","","","1.4","",""],["2"*64,"3","0","","","","",""]]
        self.template=template(self.write("baseline"),2)

    def write(self,name):
        dest=self.folder/(name+".csv")
        with dest.open("w",newline="") as f:
            w=csv.writer(f)
            w.writerow(self.keys)
            w.writerows(self.lines)
        return dest

    def test_rows_are_sets(self):
        self.lines.reverse()
        self.lines[1][3]="1"
        self.lines[1][6]="1.18"
        self.assertEqual(aligned(*self.template,self.write("test"),"gh200"),
                         dict(valid=1,missing=1,both_valid=1))
        self.lines[0][3]="0"
        self.assertEqual(aligned(*self.template,self.write("test"),"gh200")["failed"],1)

    def test_mismatch(self):
        for col,v in [(0,"2"*64),(0,"3"*64),(1,"3"),(2,"0"),(4,"1"),(5,"1.40"),(6,"1")]:
            with self.subTest(col=col,v=v):
                old=self.lines[0][col]
                self.lines[0][col]=v
                with self.assertRaises(ValueError):
                    aligned(*self.template,self.write("test"),"gh200")
                self.lines[0][col]=old
        self.lines.pop()
        with self.assertRaises(ValueError):
            aligned(*self.template,self.write("test"),"gh200")

    def test_bad_measurement(self):
        self.lines[0][4]="1"
        for v in ("NaN","Inf","0","-0.1","false"):
            self.lines[0][7]=v
            with self.assertRaises(ValueError):
                aligned(*self.template,self.write("test"),"rtx6000_ada")
            with self.assertRaises(ValueError):
                template(self.write("test"),2)

    def test_later_model_extra_is_a_signed_percentage(self):
        for board,valid,extra in [("gh200",3,6),("rtx6000_ada",4,7)]:
            self.keys[5:]=[f"{b}_extra_ratio" for b in ("a100","gh200","rtx6000_ada")]
            original=template(self.write("baseline"),2)
            self.lines[0][valid]="1"
            for point in ("-0.01","0","0.02"):
                self.lines[0][extra]=point
                self.assertEqual(aligned(*original,self.write("device_later_models"),board)["valid"],1)
            for point in ("nan","inf","-inf"):
                self.lines[0][extra]=point
                with self.assertRaises(ValueError):
                    aligned(*original,self.write("device_later_models"),board)
            self.lines[0][extra]="-1"
            with self.assertRaises(ValueError):
                aligned(*original,self.write("other"),board)
            self.lines[0][valid]=self.lines[0][extra]=""


if __name__=="__main__":
    unittest.main()
