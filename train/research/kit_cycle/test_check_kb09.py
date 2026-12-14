"""Independent trigger, branch, archive and paired-map scoring checks."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import check_kb09 as v


def sample():
    tape = np.zeros((76,24),np.int32)
    tape[:,6:9] = [20,2,9]
    tape[:,9:12] = 1
    tape[:,22:] = 65535
    tape[74,1] = 15
    tape[74,12] = 1
    return tape


def panel():
    for m in range(124):
        for rival in v.prior.RIVALS:
            for j,kit in enumerate(v.prior.ORDERS):
                for side in (0,1):
                    event = m%2==1
                    other = next(a for a in kit if a!=2) if event else None
                    data = {}
                    for arm,outcome in [('base','draw'),('dash','a'),('other','b')]:
                        tape = np.zeros((1,24),np.int32)
                        tape[0,6:9] = kit
                        if event:
                            if arm=='base':
                                tape[0,12] = 2
                            elif arm=='dash':
                                tape[0,kit.index(2)+12] = 1
                        data[arm] = dict(tape=tape,outcome=outcome if event else 'ongoing')
                    yield dict(map=m,rival=rival,order=j,side=side,kit=kit,root=0 if event else -1,
                               ability=other,alternative=other or 0,**data)


class Check(unittest.TestCase):
    def test_trigger(self):
        kit = [20,2,9]
        a = sample()
        self.assertEqual(v.trigger(a,kit),(74,20))
        for t,k,x in [(73,12,1),(74,1,5),(74,1,11),(74,2,1),(74,6,-1),
                      (74,10,0),(74,22,65535-8),(74,22,65535-32)]:
            b = a.copy()
            b[t,k] = x
            self.assertEqual(v.trigger(b,kit),(-1,None))
        a[74,9] = 0
        self.assertEqual(v.trigger(a,kit),(74,9))
        a[[74,75]] = a[[75,74]]
        self.assertEqual(v.trigger(a,kit),(-1,None))
        a[0,1] = 6
        self.assertEqual(v.trigger(a,kit),(0,20))

    def test_edits(self):
        base = dict(kit=[20,2,9],tape=sample(),ticks=304,outcome='draw')
        for ability,code in [(2,5),(20,3)]:
            branch = deepcopy(base)
            branch['tape'][74,1] = code
            branch['tape'][74,12:22] = 1
            branch['tape'][75,0:6] = 1
            v.validate_branch(base,branch,74,ability)
            for t,k in [(73,17),(74,0),(74,1),(74,2),(74,3),(74,4),(74,5),(74,11),(74,22),(74,23)]:
                bad = deepcopy(branch)
                bad['tape'][t,k] ^= 1
                with self.assertRaises(AssertionError):
                    v.validate_branch(base,bad,74,ability)
        for change in [dict(tape=branch['tape']),dict(ticks=301),dict(outcome='a')]:
            with self.assertRaises(AssertionError):
                v.validate_branch(base,dict(base,**change),-1,2)

    def test_panel(self):
        report = v.reconstruct(panel())
        self.assertEqual(report['triggered'],1488)
        group = report['groups']['all']
        self.assertEqual(group['arms']['base']['root_multiple'],1488)
        self.assertEqual(group['arms']['dash']['root_dash'],1488)
        self.assertEqual(group['arms']['other']['root_none'],1488)
        delta = group['contrasts']['dash-other']
        self.assertEqual((delta['better'],delta['worse'],delta['tied']),(1488,0,0))
        self.assertEqual(delta['early_pp'][0],50)
        self.assertAlmostEqual(delta['early_pp'][1],1.96*50/123**.5)
        self.assertEqual(delta['rock_pp'][0],25)
        self.assertEqual(delta['meteor_pp'][0],25)
        self.assertEqual(report['groups']['rock_earlier']['contrasts']['dash-base']['meteor_pp'],[0,0])
        with self.assertRaises(AssertionError):
            v.reconstruct([next(panel())]*2)

    def test_differential(self):
        import kb09_metrics as metrics

        games = list(panel())
        rng = np.random.default_rng(149021)
        for row in games:
            if row['root']<0:
                continue
            for arm in v.ARMS:
                row[arm]['outcome'] = str(rng.choice(tuple(v.SIGN)))
                row[arm]['tape'][0,12:15] = rng.integers(2,size=3)
        expected = v.reconstruct(reversed(games))
        actual = metrics.score(games)
        v.old.compare(actual,expected)
        actual['groups']['order5']['contrasts']['other-base']['meteor_pp'][1] += .01
        with self.assertRaises(AssertionError):
            v.old.compare(actual,expected)

    def test_archive(self):
        tape = np.full((150,248,24),-1,np.int32)
        tape[0] = 0
        tape[0,:,6:9] = (9,20,2)
        tape[0,:,22:] = 65535
        ticks = np.full(248,4,np.int32)
        result = np.arange(248,dtype=np.int32)%3
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'batch.npz'
            np.savez(path,tape=tape,ticks=ticks,result=result)
            v.read(path,v.c.sha(path))
            with self.assertRaises(AssertionError):
                v.read(path,'wrong')
            tape[1,0,1] = 0
            np.savez(path,tape=tape,ticks=ticks,result=result)
            with self.assertRaises(AssertionError):
                v.read(path,v.c.sha(path))


if __name__=='__main__':
    unittest.main()
