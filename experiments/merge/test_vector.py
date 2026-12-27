import unittest

from .vector_report import geometry


class WidthTests(unittest.TestCase):

    def test_work_mapping(self):
        for width in (1,4,8,16):
            for h in (1,9,137,255,256,511,1023,1024,1025,4096,4112):
                for shift in (0,1,6):
                    n=21
                    rows=[]
                    b=min(h,256)
                    for j in range(n):
                        a=shift+j*h
                        start=0
                        while (start+a)%width and start<h:
                            start+=1
                        end=h-(h-start)%width
                        work=set(range(start))
                        for k in range(start,end,width):
                            work.add(((k-start)//width)%b)
                        work.update(range(h-end))
                        rows.append(len(work))
                    counts=geometry(n,h,shift,width)
                    self.assertEqual((min(rows),max(rows)),(counts["reading_min"],counts["reading_max"]))
                    self.assertEqual(sum(rows)/n,counts["reading_mean"])

    def test_full_block(self):
        self.assertEqual(geometry(4096,4096,0,16)["reading_min"],256)
        self.assertEqual(geometry(4096,1024,0,16)["reading_max"],64)
        self.assertEqual(geometry(4096,1024,1,16)["reading_max"],63)
        self.assertEqual(geometry(4096,1023,0,16)["aligned_whole"],0)
