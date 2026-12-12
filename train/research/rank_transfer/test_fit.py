"""Only synthetic paired labels. No simulator, fixtures, weights or experiment files."""
import json
import unittest

import numpy as np

import fit


MENU = np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0], [0, 3, 0]], np.int32)


def split(levels):
    n = len(levels)
    return dict(y=np.zeros((n, 512), np.float32), kit=np.zeros((n, 3), np.int32),
                menu=np.tile(MENU, (n, 1, 1)), adv=np.zeros((n, 2, 4)), level=np.array(levels))


class Tests(unittest.TestCase):
    def test_discrete_deltas(self):
        row = split([1])
        row['kit'][0] = [39, 39, 0]
        row['y'][0, :2] = [1.25, -.5]
        row['menu'][0] = [[1, 7, 4], [0, 0, 0], [1, 8, 4], [255, 4, 1]]
        x = fit._features(row['y'], row['kit'], row['menu'])[0]
        self.assertEqual(x.shape, (3, 2098))
        np.testing.assert_array_equal(x[:, :4], [[-1,-1,-1,0], [-1,-1,-1,1], [-1,-1,0,0]])
        np.testing.assert_array_equal(x[:, 42], [-2,-2,-1])
        self.assertFalse(x[:, 4:42].any())
        np.testing.assert_allclose(x[:, 43:45], [[-1,0], [0,0], [np.cos(2*np.pi/255)-1,-np.sin(2*np.pi/255)]])
        np.testing.assert_array_equal(x[0,45:50], [1,0,0,0,-1])
        expected = np.array([[-1.25,.5]]*3 + [[1.25,-.5]])
        np.testing.assert_array_equal(x[1,50:].reshape(4,512)[:, :2], expected)

    def test_ridge_against_independent_dual_and_placebo(self):
        train, val = split([0,0,1,1]), split([3,3,4])
        train['y'][:, 0] = [-3,-1,1,3]
        # Jump, ability one, and their products with y[0] are the only varying features.
        bits = np.array([[1,0], [0,1], [1,1]])
        feat = np.concatenate([np.tile(bits, (4,1)),
                               (train['y'][:,None,:1]*bits).reshape(-1,2)], axis=1)
        target = (feat @ [.1, -.2, .3, .1] - .2).reshape(4,3)
        train['adv'][:, 0, 1:] = target + .25
        train['adv'][:, 1, 1:] = target - .25
        val['y'][:, 0] = [-4,1,3]
        val['adv'] = np.arange(24).reshape(3,2,4) * .01
        val['adv'][:, :, 0] = 0
        model, report = fit.fit(train, val)
        model = json.loads(json.dumps(model, allow_nan=False))
        json.dumps(report, allow_nan=False)
        z = (feat - feat.mean(0))/feat.std(0)
        alpha = np.linalg.solve(z@z.T + .01*len(z)*np.eye(len(z)), target.ravel()-target.mean())
        preds = np.array([fit.predict(model, y, [0]*3, MENU) for y in train['y']])
        np.testing.assert_allclose(preds[:, 1:].ravel(), target.mean() + z@(z.T@alpha), atol=1e-12)
        self.assertFalse(preds[:, 0].any())
        self.assertEqual(report['active_features'], 4)
        self.assertEqual(model['p'], .5)
        s = val['adv'][np.arange(3), :, [0, 1, 3]]
        p = .5 * val['adv'][:, :, 1:].mean(axis=2)
        paired = report['valid']['paired']
        for name, delta in [('S-R', s), ('P-R', p), ('S-P', s-p)]:
            np.testing.assert_allclose(paired[name]['streams'], delta.mean(axis=0))
            np.testing.assert_allclose(paired[name]['by_level'], [delta[:2].mean(), delta[2].mean()])
            self.assertAlmostEqual(paired[name]['mean'], delta.mean())
        self.assertEqual([fit.placebo(model, u, j) for u in (.49, .5) for j in range(3)], [1,2,3,0,0,0])
        for u,j in [(0, -1), (1, 0), (.1, 3), (.9, .7), (np.nan, 0)]:
            with self.assertRaises(ValueError):
                fit.placebo(model, u, j)

    def test_no_validation_or_auxiliary_leak(self):
        train, val = split([1,2]), split([3])
        train['adv'][:, :, 1] = .4
        first, _ = fit.fit(train, val)
        val['adv'][:, :, 1:] = -100
        val['y'] += 70
        val['kit'] += 3
        train.update(critic=object(), logp=object(), rival=object(), ready=object())
        second, _ = fit.fit(train, val)
        self.assertEqual(first, second)
        raw_first = fit.predict(first, train['y'][0], train['kit'][0], MENU)
        order = [0, 3, 1, 2]
        np.testing.assert_array_equal(fit.predict(first, train['y'][0], train['kit'][0], MENU[order]),
                                      raw_first[order])

    def test_ties(self):
        model = dict(version=fit.VERSION, w=[0.]*fit.WIDTH, bias=0., p=0.)
        for b, expected in [(0., 0), (-.1, 0), (.1, 1)]:
            model['bias'] = b
            self.assertEqual(fit.choose(model, np.zeros(512), [0]*3, MENU), expected)
        self.assertEqual(fit.placebo(model, 0., 0), 0)
        self.assertEqual(fit.placebo(dict(model, p=1.), np.nextafter(1.,0.), 2), 3)

    def test_fail_closed(self):
        train = split([1])
        for val in (split([1]), split([]), dict(split([2]), adv=np.ones((1,2,4))),
                    dict(split([2]), y=np.full((1,512), np.inf)), dict(split([2]), kit=[[2,3,40]]),
                    dict(split([2]), menu=[MENU[[0,1,2,0]]]), dict(split([2]), menu=[MENU+.1]),
                    dict(split([2]), menu=[MENU+[256,0,0]])):
            with self.assertRaises(ValueError):
                fit.fit(train, val)


if __name__ == '__main__':
    unittest.main()
