"""Synthetic wire layouts. Use the same pinned environment as measure.py."""
import ctypes as C
import unittest

import intervene as i


def wire(motion=(1, -2, 3, -4)):
    h = i.Header(tick=240, episode_ticks=0, warmup_ticks=240, player_count=2,
                 entity_count=14, slime_count=2)
    entities = [i.Entity(id=j) for j in range(1, 14)]
    entities.append(i.Entity(id=14, kind=2, layer=11, flags=1, **dict(zip(i.FIELDS, motion))))
    return (bytes(h) + bytes(i.Player())*2 + b''.join(map(bytes, entities))
            + bytes(i.Slime())*2 + bytes(i.Telemetry())*2)


class Checks(unittest.TestCase):
    def test_exact_bytes(self):
        original = bytearray(wire())
        donor = bytearray(wire((-99, 98, -97, 96)))
        donor[-1] = 255  # never copy unrelated telemetry
        for n in range(5):
            for fields in i.combinations(i.FIELDS, n):
                result = i.transplant(original, donor, fields)
                expected = [b if k in fields else a for k, a, b in
                            zip(i.FIELDS, (1,-2,3,-4), (-99,98,-97,96))]
                self.assertEqual(result, wire(expected))
        self.assertEqual(original, wire())
        self.assertEqual(donor, wire((-99,98,-97,96))[:-1]+b'\xff')

    def test_wrong_layout(self):
        data = wire()
        for bad in (data[:-1], data+b'\0'):
            with self.assertRaises(AssertionError):
                i.transplant(bad, data, ())
        for key in ('tick','warmup_ticks','player_count','slime_count','entity_count'):
            bad = bytearray(data)
            setattr(i.Header.from_buffer(bad), key, 0)
            with self.assertRaises(AssertionError):
                i.transplant(data, bad, ())

    def test_wrong_entity(self):
        for index,key in [(0,'id'), (13,'id'), (13,'layer'), (13,'kind'), (13,'flags'), (13,'owner')]:
            bad = bytearray(wire())
            offset = C.sizeof(i.Header)+2*C.sizeof(i.Player)+index*C.sizeof(i.Entity)
            e = i.Entity.from_buffer(bad, offset)
            setattr(e, key, getattr(e, key)^1)
            with self.assertRaises(AssertionError):
                i.transplant(wire(), bad, i.FIELDS)

    def test_motion_only(self):
        for fields in [('x','x'), ('flags',), ('rotation',), ('vx','id')]:
            with self.assertRaises(AssertionError):
                i.transplant(wire(), wire(), fields)


if __name__ == '__main__':
    unittest.main()
