from collections import Counter
import sys
import unittest
from unittest.mock import patch

import long_run as s
from long_run import o


class Assignment(unittest.TestCase):
    def test_tables(self):
        rows = {name:s.rows({'name':name}) for name in s.ARMS}
        self.assertEqual(len({tuple(tuple(x[3:]) for x in tab) for tab in rows.values()}),1)
        old = o.read(s.PREVIOUS/'plan.json')['spec']['tables']
        self.assertEqual({k:rows[k] for k in old},old)
        changes = Counter()
        removed = Counter()
        for i,(a,b) in enumerate(zip(rows['joint'],rows['tilted'],strict=True)):
            if a!=b:
                self.assertEqual(a,rows['roll'][i])
                self.assertEqual(b,rows['bow'][i])
                changes[tuple(a[3:])]+=1
                removed[tuple(a[:3])]+=1
        self.assertEqual(sum(changes.values()),26)
        self.assertEqual([changes[tuple(c)] for _,c in o.k.FILM],[3,3])
        self.assertEqual(sorted(removed.values()),[4,4,4,4,5,5])
        counts = Counter(tuple(x[:3]) for x in rows['tilted'])
        self.assertEqual({v for k,v in counts.items() if sorted(k)==[14,16,28]},{17})
        self.assertEqual(sum(v for k,v in counts.items() if sorted(k)==[4,26,37]),154)

    def test_bound_engine(self):
        with s.bind(),patch.object(o,'spec',s.spec),o.bind(),patch.object(o.t,'spec',s.spec):
            self.assertEqual(o.t.folder(False),s.OUT)
            self.assertEqual(o.t.ENGINE,s.FILE)
            jobs = o.t.jobs(False)
            self.assertEqual(sum(j['updates'] for j in jobs)*o.rsp.BATCH,983040000)
            self.assertEqual({j['seed'] for j in jobs},{127813})
            self.assertEqual(len({seed>>8 for seed in (112679,118931,121529,s.SEED)}),4)
            for job in jobs:
                argv = job['argv']
                self.assertEqual(argv[argv.index('--init-weights')+1],str(o.PARENT))
                self.assertEqual(int(argv[argv.index('--steps')+1]),s.ARMS[job['name']]*24576)
                self.assertEqual(o.t.config(job)['loadouts']['lineups'],s.rows(job))
            with patch.object(sys,'argv',[str(s.FILE),'run','film','bad','0']):
                with self.assertRaises(ValueError):
                    o.worker()
        self.assertEqual(o.OUT,s.PREVIOUS)


if __name__=='__main__':
    unittest.main()
