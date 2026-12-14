"""Independent trigger, mutation and score checks using synthetic inputs."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import check_kb05 as v


def tape():
    a = np.zeros((76,24),np.int32)
    a[:,6:9] = [26,37,4]
    a[:,9:12] = 1
    a[:,22:] = 65535
    a[74,1] = 15
    a[74,12] = 1
    return a


class Audit(unittest.TestCase):
    def test_trigger(self):
        a = tape()
        kit = [26,37,4]
        self.assertEqual(v.trigger(a,kit),74)
        for t,k,x in [(73,12,1),(74,1,3),(74,1,9),(74,2,1),(74,6,-1),
                      (74,9,0),(74,11,0),(74,22,65535-8),(74,22,65535-512)]:
            b = a.copy()
            b[t,k] = x
            self.assertEqual(v.trigger(b,kit),-1)
        a[[74,75]] = a[[75,74]]
        self.assertEqual(v.trigger(a,kit),-1)
        a[0,1] = 10
        self.assertEqual(v.trigger(a,kit),0)

    def test_edits(self):
        base = dict(kit=[26,37,4],tape=tape(),ticks=304,outcome='draw')
        for ability,code in [(4,9),(26,3)]:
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
                v.validate_branch(base,dict(base,**change),-1,4)

    def test_report(self):
        from test_kb05_metrics import panel
        from kb05_metrics import score
        result = v.reconstruct(panel())
        v.old.compare(score(panel()),result)
        self.assertEqual(result['groups']['all']['deltas_pp']['drill-bow']['early_pp'][0],25)
        with self.assertRaises(AssertionError):
            v.reconstruct([next(panel())]*2)

    def test_storage(self):
        with TemporaryDirectory() as tmp:
            from test_check_kb04 import batch
            tape,ticks,result = batch()
            path = Path(tmp)/'batch.npz'
            np.savez(path,tape=tape,ticks=ticks,result=result)
            v.read(path,v.c.sha(path))
            with self.assertRaises(AssertionError):
                v.read(path,'wrong')
            np.savez(path,tape=tape,ticks=ticks,result=result,extra=1)
            with self.assertRaises(AssertionError):
                v.read(path,v.c.sha(path))


if __name__=='__main__':
    unittest.main()
