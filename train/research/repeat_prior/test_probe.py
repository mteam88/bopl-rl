import unittest

import probe as p
import numpy as np


class TestPrior(unittest.TestCase):
    def test_flat_null(self):
        prev = np.array([2,4,8,8])
        age = np.array([1,1,1,2])
        logits = np.zeros((4,8))
        biased = logits + p.shift(prev, age, 'tail')
        np.testing.assert_allclose(p.moments(biased, prev)[:,0], [1/12]*3+[.75])
        fixed = p.fixed_rows(dict(prev=prev, age=age, logits=logits))['eligible']
        self.assertAlmostEqual(fixed['tail']['repeat'], .25)
        for k in fixed['tail']:
            self.assertAlmostEqual(fixed['tail'][k], fixed['placebo'][k])
        self.assertAlmostEqual(1+(1/12)/(1-.75), 4/3)
        self.assertAlmostEqual((1/12)*.75**7/.25**8, 729)

    def test_nonflat(self):
        gen = np.random.default_rng(63542)
        base = gen.normal(size=(100,8))
        prev = gen.choice([2,4,8], 100)
        age = gen.integers(1,5,100)
        tag = gen.random(100) < .25
        for arm, high in [('tail', age>=2), ('placebo', tag)]:
            biased = base + p.shift(prev, age, arm, tag)
            q = p.moments(base, prev)[:,0]
            r = np.where(high, 9., 3/11)
            np.testing.assert_allclose(p.moments(biased, prev)[:,0], r*q/(1-q+r*q))
            # Jump odds given a slot are unchanged, not necessarily marginal jump odds.
            np.testing.assert_allclose(biased[:,1::2]-biased[:,::2], base[:,1::2]-base[:,::2])

    def test_reset_jump_switch_release_and_idle(self):
        prev = age = np.zeros(2, dtype=int)
        for arm in p.ARMS:
            self.assertFalse(p.shift(prev, age, arm, True).any())
        for buttons, expected in [([4,5], [1,1]), ([5,4], [2,2]), ([2,4], [1,3]),
                                  ([1,0], [0,0]), ([3,9], [1,1])]:
            prev, age = p.advance(prev, age, np.array(buttons))
            np.testing.assert_array_equal(age, expected)

    def test_count_once_and_censor(self):
        n = 13
        t = dict(prev=np.array([0]+[2]*10+[0,4]), age=np.array([0]+list(range(1,11))+[0,1]),
                 buttons=np.array([2]*9+[3,0,4,5]), last=np.arange(n)==n-1,
                 high=np.zeros(n, dtype=bool), activations=np.zeros(n), biased=np.zeros((n,8)))
        s = p.summary(t)
        self.assertEqual([s[k] for k in ('starts','reaches4','reaches9','window_end_short')], [2,1,1,1])
        self.assertEqual(s['mean_observed_length'], 6)


if __name__ == '__main__':
    unittest.main()
