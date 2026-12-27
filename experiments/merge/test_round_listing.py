from unittest import TestCase
from hashlib import sha256
from .round_listing import branches,parse,authenticate,NAMES


class TestStatic(TestCase):
    def test_control(self):
        lines=["FCHK P0, R26, R2","FFMA R0, -R2, R11, R26","@!P0 BRA 0x50",
               "MOV R10, 0x50","CALL.REL.NOINC 0x1530","BSYNC B0"]
        def control(seq):
            values=[parse("/*%04x*/    %s ; /* unused */"%(j*16,t)) for j,t in enumerate(seq)]
            row,=list(branches(values))
            return row
        self.assertEqual(control(lines)["matched"],1)
        self.assertEqual(control(lines)["dest"],"0x1530")
        for replacement in (["FSETP.GE.AND P0, PT, R9, R4, PT",lines[2]],
                            [lines[1],"@!P0 BRA 0x40"],[lines[1],"@!P1 BRA 0x50"]):
            self.assertEqual(control(lines[:1]+replacement+lines[3:])["matched"],0)

    def test_authenticate(self):
        text="/*0000*/ BSYNC B0 ;"
        record=dict(listing=sha256(text.encode()).hexdigest(),instructions=1,**dict.fromkeys(NAMES,0))
        authenticate(record,[text])
        with self.assertRaises(AssertionError):
            authenticate(record,[text.replace("B0","B1")])
