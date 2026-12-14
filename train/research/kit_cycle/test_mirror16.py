import unittest
from pathlib import Path
import mirror16 as km
import matthew16 as m


class Mirrors(unittest.TestCase):
    def test_schedule(self):
        with km.context():
            plan = m.spec()
            self.assertEqual(Path(m.__file__),Path(km.__file__).resolve())
            self.assertEqual((m.OUT.name,plan['study']),('km02','KM02'))
            streams = []
            for i,(_,a,b,kw,_) in enumerate(plan['tasks']):
                self.assertEqual(kw['seed_base'],630000000+1000*(i//2))
                self.assertEqual(kw['a_kits'],kw['b_kits'])
                for kit in plan['kits']:
                    self.assertEqual(kw['a_kits'].count(kit),16)
                rows = m.h.schedule(kw)
                self.assertEqual(len({x['map'] for x in rows}),124)
                for x in rows:
                    x.update(ticks=7000,outcome='a' if a=='ordinary' or x['side'] else 'b')
                streams.append((a,b,rows))
            score = m.summarize(streams,plan['kits'])
            self.assertTrue(score['deficit_repeated'])
            self.assertEqual(score['all']['delta_pp'],[-50,0])
            self.assertEqual(score['focus']['n'],192)
            self.assertTrue(all(x['n']==64 and x['late_delta_pp']==[0,0] for x in score['combos']))
            streams[-1][2][0]['kits'][0] = -1
            with self.assertRaisesRegex(ValueError,'mirror fixture'):
                m.summarize(streams,plan['kits'])
        self.assertEqual(m.OUT.name,'km01')


if __name__=='__main__':
    unittest.main()
