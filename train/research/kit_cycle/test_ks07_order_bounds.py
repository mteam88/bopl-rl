from itertools import product
from unittest import TestCase

import numpy as np

from ks07_order_bounds import bounds


class OrderBounds(TestCase):
    def test_all_intervals(self):
        for bits in product((False, True), repeat=5):
            for mid in range(5):
                for end in range(mid, 5):
                    spans = bits[:mid+1], bits[mid:end+1]
                    expected = [128 * sum(fn(s) for s in spans) for fn in (all, any)]
                    self.assertEqual(bounds(bits, np.array([0, mid, end])).tolist(), expected)
