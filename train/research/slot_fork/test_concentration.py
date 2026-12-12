import unittest
from collections import Counter

from concentration import summarize


def episode(skip, total, *, overflow=0, first_skip=0):
    counts = Counter(skipped_lower=skip, comparable=total)
    first = Counter(skipped_lower=first_skip, comparable=int(total > 0))
    return dict(counts=counts, first=first, distinct=Counter(), overflow=overflow)


class Sensitivity(unittest.TestCase):
    def test_episode_weight_and_removal(self):
        result = summarize([episode(2, 2, overflow=6, first_skip=1), episode(1, 4), episode(0, 0)])
        self.assertEqual(result['overflow'], 6)
        self.assertEqual(result['all']['skip_equal_episode'], .625)
        self.assertEqual(result['all']['skip_leave_one_out'], [.25, 1.])
        self.assertEqual(result['all']['counts']['comparable'], dict(n=6, episodes=2, largest=4))
        self.assertEqual(result['clean']['episodes'], 2)
        self.assertEqual(result['clean']['skip_equal_episode'], .25)
        self.assertIsNone(result['clean']['skip_leave_one_out'])
        self.assertEqual(result['first_choice']['skip_equal_episode'], .5)
        self.assertIsNone(result['distinct_start_kit']['skip_equal_episode'])

    def test_zero_is_not_missing(self):
        result = summarize([episode(0, 2, overflow=1), episode(0, 3, overflow=1)])
        self.assertEqual(result['all']['skip_leave_one_out'], [0., 0.])
        self.assertEqual(result['all']['skip_equal_episode'], 0.)
        self.assertIsNone(result['clean']['skip_equal_episode'])
        self.assertEqual(result['clean']['counts']['comparable']['largest'], 0)


if __name__ == '__main__':
    unittest.main()
