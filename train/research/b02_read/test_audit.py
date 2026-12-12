"""Entirely synthetic outcomes. No run directories, weights, enrolled tasks or device access."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0,str(Path(__file__).resolve().parent))
import audit as a


class TestBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel, cls.blocks = a.schedule()

    def test_closed_first(self):
        f = Mock()
        with self.assertRaisesRegex(ValueError,'wrong external pin'):
            a.audit(f,'bad')
        with self.assertRaisesRegex(ValueError,'not closed'):
            a.audit(Path(__file__).resolve(),a.PIN)

    def test_schedule(self):
        self.assertEqual(self.panel['batch_sha256'],'e2917db57c2877ad7f1706e5e4e2ba76972784617af9b18e556d4a6e5c754045')
        self.assertEqual(len({r['seed'] for *_,rows in self.blocks.values() for r in rows}),992)
        for name,(label,_,base,rows) in self.blocks.items():
            if label['block']==0:
                after = self.blocks[name.replace('_0_','_1_')][-1]
                self.assertEqual({r['map']:r['kits'] for r in rows if r['side']==0},
                                 {r['map']:r['kits'] for r in after if r['side']==1})

    def test_reconstruction(self):
        groups = defaultdict(list)
        stream = sha256()
        for name,(label,actor,base,tasks) in self.blocks.items():
            rows = []
            for t in tasks:
                mid = label['rung']==a.STEPS['mid']
                tie = not mid and t['map']%2
                rows.append(dict(t,a=str(actor.resolve()),b=str(a.BASE.resolve()),seed_base=base,
                                 outcome='b' if mid else 'draw' if tie else 'a',draw_kind='timeout' if tie else None,
                                 ticks=10800 if tie else 6960 if mid and t['side']==1 else 6959,
                                 behavior=dict(latched_a=0,chords_a=0,hold_gt0_a=0)))
            def check():
                return a.read_batch(b''.join(map(a.canonical,rows)),label,actor,base,tasks,stream,groups)
            rec = check()
            self.assertEqual(rec['draws'],0 if mid else 124)
        for arm in a.ARMS:
            got = a.trajectory(groups,arm)
            self.assertEqual((got['mid']['games'],got['final']['timeouts']),(1984,992))
            self.assertEqual((got['mid']['gap'],got['final']['gap'],got['growth']),(-.5,.25,.75))
            self.assertEqual(got['late_as_draw_growth'],.5)
            self.assertEqual(got['by_seat']['1']['mid']['late_as_draw'],.5)
            self.assertAlmostEqual(got['intervals']['growth']['simultaneous_ci'][0],.75-.25*a.Z/123**.5)
            with self.assertRaisesRegex(ValueError,'late_as_draw_growth'):
                a.compare(dict(got,late_as_draw_growth=.5001),got)
        rows[0]['behavior']['chords_a']=1
        with self.assertRaisesRegex(ValueError,'direct leak'):
            check()
        rows[0]['map']=True
        with self.assertRaisesRegex(ValueError,'wrong task'):
            check()
        rows.pop()
        with self.assertRaisesRegex(ValueError,'block size'):
            check()


if __name__=='__main__':
    unittest.main()
