import unittest

from behavior import describe


class BehaviorTest(unittest.TestCase):
    def test_denominators_and_cutoff(self):
        b = dict(free_a=2, latched_a=2, decisions=4, hold_gt0_a=1, chords_a=3, starts_a=3,
                 four_plus_a=1, idle_max_s_a=0., engage_s=None)
        first = dict(ticks=6959, outcome='b', deaths=[dict(self=0, environment=1, opponent=0), {}],
                     pre_sd_credited=[0, 2], behavior=b)
        second = dict(first, ticks=6960, outcome='a', pre_sd_credited=[0, 0],
                      behavior=dict(b, free_a=1, latched_a=9, decisions=10, engage_s=0., starts_a=1))
        group = describe([first, second])
        self.assertEqual(group['latched'], 11/14)
        self.assertEqual(group['commit_given_free'], 2/3)
        self.assertEqual(group['sustained_given_start'], .5)
        self.assertEqual(group['close_median_s'], 0.)
        self.assertEqual(group['never_close'], 1)
        self.assertEqual(group['phases']['early']['self_env_losses'], 1)
        self.assertEqual(group['phases']['late']['net_wins'], 1)
        self.assertEqual(group['counts']['pre_cutoff_credit_b'], 2)
        with self.assertRaisesRegex(ValueError, 'button counts'):
            describe([dict(first, behavior=dict(b, free_a=1))])
