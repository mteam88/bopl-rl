from unittest import TestCase, main

import numpy as np
import kb15_jump as j


class Jump(TestCase):
    def test_paired(self):
        data = np.zeros((2,124,4), int)
        for i in range(124):
            n = 1 + i%2
            data[0,i] = [n, 100*(i%2), 0, 0]
            data[1,i] = [2*n, 200*(i%2), -100, 50*(i%2)]
        result = j.split(('off','on'), data)
        self.assertEqual(result['on_minus_off']['keep2'], [0,0])
        self.assertAlmostEqual(result['on']['keep2'][0], 100/3)
        self.assertAlmostEqual(result['on']['keep2'][1], 1.96*(200/9)/np.sqrt(123))
        self.assertEqual(result['on']['n'], 372)

    def test_missing(self):
        data = np.zeros((2,124,4), int)
        data[0,0] = [1, 100, 0, -50]
        result = j.split(('one','both'), data)
        self.assertEqual(result['one']['maps'], 1)
        self.assertEqual(result['one']['score'], [-50,0])
        self.assertIsNone(result['both']['keep4'])
        self.assertIsNone(result['both_minus_one']['keep2'])

    def test_original(self):
        for jump in (0,1):
            for extra in (4,12):
                a = np.zeros((35,24), int)
                a[31:35,1] = 2
                a[31,1] |= jump | extra
                b = a.copy()
                b[31,1] = 2 | jump
                b[33:,1] = 0
                row = dict(root=31, order=0, kit=(16,28,14), map=3,
                           base=dict(tape=a,ticks=140,outcome='draw'),
                           early=dict(tape=b,ticks=140,outcome='a'))
                self.assertEqual(j.contribution(row), (3,(jump, int(extra==12)),(1,0,-100,50)))


if __name__ == '__main__':
    main()
