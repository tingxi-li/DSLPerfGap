"""Exercise the offline reader on a synthetic ELF64 layout."""
import struct
import unittest
from .clean_code import sections


class TextReader(unittest.TestCase):
    def test_elf_sections(self):
        header=bytearray(64)
        header[:6]=b"\x7fELF\x02\x01"
        struct.pack_into("<Q",header,40,64)
        struct.pack_into("<HHH",header,58,64,4,1)
        start=64*5
        names=b"\0.names\0.text.1\0.bytes\0"
        data=b"abcdefghijklmnop"
        def section(n,t,f,l,m):
            return struct.pack("<IIQQQQIIQQ",n,t,f,0,l,m,0,0,0,0)
        blob=bytes(header)+bytes(64)+section(1,3,0,start,len(names))
        blob+=section(8,1,6,start+len(names),len(data))
        blob+=section(16,1,2,start+len(names),len(data))
        blob+=names+data
        self.assertEqual(list(sections(blob)),[(b".text.1",data)])
        with self.assertRaises(AssertionError):
            list(sections(blob[:-1]))

    def test_not_elf(self):
        with self.assertRaises(AssertionError):
            list(sections(b"data"))


if __name__=="__main__":
    unittest.main()
