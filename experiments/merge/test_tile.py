from unittest import TestCase
from .tile_grid import API, compare_to, grid, names
from .tile_report import interaction


class Tiles(TestCase):
    def test_coverage(self):
        self.assertEqual(len(set(grid())),40)
        for m,c,d in grid():
            combos=names(d)
            self.assertEqual(len(combos),2 if d>0 else 4 if d else 16)
            self.assertTrue(all(c*z>=c+d for z,mask in combos.values()))
            present={a for pair in compare_to(d) for a in pair}
            self.assertSetEqual(present,set(API)|set(combos))

    def test_reference(self):
        z={"small":[2.]*31,"large":[5.]*31,"smallxyn":[4.]*31,"largexyn":[10.]*31}
        self.assertEqual(interaction(z),dict(ratio=1.,lo=1.,hi=1.))
        self.assertEqual(interaction(dict(z,largexyn=[20.]*31))["ratio"],2.)
