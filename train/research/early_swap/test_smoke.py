"""Only synthetic packets; no model, world or shim."""
import struct
import unittest

if __package__:
    from .smoke import Publications
else:
    from smoke import Publications


def packet(x, y, other=123):
    return struct.pack('<III', x, y, other)


class PublicationTest(unittest.TestCase):
    def test_shared_namespace(self):
        pub = Publications()
        for a, b in ((7, 7), (8, 7), (7, 0)):
            pub.record(packet(a, b), [0, 4])
        for a, b, x, y in ((7, 7, 9, 9), (8, 7, 7, 9), (7, 0, 9, 0)):
            self.assertEqual(pub.compare(packet(x, y), [0, 4]), packet(a, b))
        self.assertEqual((pub.index, pub.renamed), (3, 3))

    def test_reject_merge_zero_rename_shape_and_payload(self):
        for new, offsets in ((packet(2, 2), [0, 4]), (packet(0, 3), [0, 4]),
                             (packet(4, 3), [0, 4]), (packet(2, 3), [0]),
                             (packet(2, 3, 111), [0, 4])):
            pub = Publications()
            pub.record(packet(1, 1), [0, 4])
            pub.record(packet(1, 2), [0, 4])
            pub.compare(packet(2, 2), [0, 4])
            with self.assertRaises(AssertionError):
                pub.compare(new, offsets)


if __name__ == '__main__':
    unittest.main()
