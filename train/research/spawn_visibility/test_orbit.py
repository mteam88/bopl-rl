"""Boundary conditions for the isolated orbit normalization test."""
import itertools
import unittest

from orbit import underflow


class Tiny(unittest.TestCase):
    def test_zero_and_adjacent_values(self):
        self.assertFalse(underflow(0, 0))
        for sign in (-1, 1):
            for n in (1, 16384, 65535, 65536, 65537):
                for x, y in ((sign*n, 0), (0, sign*n)):
                    self.assertIs(underflow(x, y), n < 65536)

    def test_shift_each_product_before_adding(self):
        for a, b in itertools.product((-1, 1), repeat=2):
            self.assertTrue(underflow(a*50000, b*50000))
            self.assertTrue(underflow(a*65535, b*65535))
            self.assertFalse(underflow(a*65535, b*65536))
