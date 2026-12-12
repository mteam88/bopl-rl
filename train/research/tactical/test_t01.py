"""Synthetic T01 only; no models, artifacts, environment or GPU."""
import json
import unittest

from score_t01 import ARMS, N, ORDERS, analyze, pick, points, tape, validate_group


def trio(f, side, diverge=True):
    out = {}
    draw = tape(f['policy'],side)[1]
    scores = [-1,0,0,0]
    scores[ORDERS[draw][0]] = -1  # U will take the losing alternative
    for a in ARMS:
        losses = [] if a=='R' else [[0,[-1]*4,0]]
        if a!='R' and diverge:
            losses.append([1,scores,pick(scores,a,draw)])
        b = 0 if a=='R' else 3+3*len(losses)
        wins = a=='T' and diverge
        out[a] = dict(level=f['level'],seed=f['seed'],side=side,kits=[f['mine'],f['theirs']][::1-2*side],
                      flags=5,ticks=11,decisions=3,sd=0,history=('c' if wins else 'a')*64,overflow=0,
                      players=[2,0] if wins==(side==0) else [0,2],losses=losses,branches=b,fork_ticks=b*5)
    return out


class TestT01(unittest.TestCase):
    f = dict(level=0,seed=100,policy=15,mine=[4,2,14],theirs=[3,4,2])

    def test_tie_break(self):
        for s in ([0,1,1,0],[-1]*4):
            for a in ARMS:
                self.assertEqual(pick(s,a,1),0)
        for i,order in enumerate(ORDERS):
            for a in 'TU':
                self.assertEqual(pick([-1,0,0,0],a,i),order[0])
        counts = [pick([-1,1,0,1],'T',i) for i in range(6)]
        self.assertEqual(sorted(counts),[1]*3+[3]*3)

    def test_draws_and_seats(self):
        r = trio(self.f,1)['T']
        self.assertEqual(points(r),1.)
        for bits in ([0,0],[2,2]):
            self.assertEqual(points(dict(r,players=bits)),.5)
        self.assertEqual(points(dict(r,flags=7,ticks=10800)),.5)
        self.assertEqual(points(dict(r,side=0)),0.)

    def test_tamper(self):
        for change in (dict(flags=7),dict(sd=3),dict(history='b'*64),dict(players=[2,0]),
                       dict(losses=[[1,[-1]*4,0]]),dict(branches=0),dict(overflow=42),dict(kits=[])):
            g = trio(self.f,0,False)
            validate_group(g,self.f,0)
            g['U'].update(change)
            with self.subTest(change=change), self.assertRaises(AssertionError):
                validate_group(g,self.f,0)
        g = trio(self.f,0)
        validate_group(g,self.f,0)
        g['U']['losses'][1][2] = g['T']['losses'][1][2]
        with self.assertRaises(AssertionError):
            validate_group(g,self.f,0)

    def test_synthetic_panel(self):
        fs = [dict(self.f,policy=200+j,seed=5000+j,level=(j//2)%124,
                   track=('generalist','stress')[j%2]) for j in range(N//2)]
        gs = [trio(f,i,diverge=f['level']<62) for f in fs for i in (0,1)]
        r = analyze(fs,gs)
        json.dumps(r,allow_nan=False)
        self.assertTrue(r['gate']['replicate'])
        self.assertEqual(r['all']['arms']['T']['wld'],[N//2,N//2,0])
        self.assertEqual(r['all']['effects']['T-U']['score']['seat_deltas'],[.5,.5])
        lo,hi = r['all']['effects']['T-R']['score']['ci95']
        self.assertTrue(.38<lo<.44 and .56<hi<.62)  # 124 independent map bundles, not 1,984 legs
        for g in gs:
            if g['T']['level']<62:
                g['T'].update(sd=4,ticks=10800,flags=7,decisions=2700,branches=2706,fork_ticks=3000)
        checks = analyze(fs,gs)['gate']['checks']
        self.assertTrue(checks['positive'])
        self.assertFalse(checks['timeout'])
        with self.assertRaises(AssertionError):
            analyze(fs,gs[:-1])
        with self.assertRaises(AssertionError):
            analyze(fs,list(reversed(gs)))


if __name__ == '__main__':
    unittest.main()
