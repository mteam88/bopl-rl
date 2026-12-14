import unittest

import kq02_effects as e


class Effects(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batches = []
        for name,family,actor,rival,rows in e.c.fixtures():
            if family=='other':
                continue
            first = name.split('_')[2]=='0'
            for row in rows:
                # Ordinary wins every game late. Specialist wins in the film
                # order early and loses all other orders in the middle.
                if actor=='ordinary':
                    row.update(outcome='a',ticks=6960)
                elif family==actor:
                    row.update(outcome='a' if first else 'b',ticks=600 if first else 601)
                else:
                    row.update(outcome='draw',ticks=6959)
                n = (row['ticks']+3)//4
                # Ordinary follows one ability through all orders. Everyone
                # else follows physical slot one. Jump is always held.
                slot = row['a_kit'].index(e.c.KITS[family][0][0]) if actor=='ordinary' else 1
                row['behavior'] = dict(decisions=n,buttons_a=[n]+[n if i==slot else 0 for i in range(3)])
            cls.batches.append((family,actor,rival,rows))

    def test_phase_accounting_and_paired_rotation(self):
        result = e.contrasts(self.batches[::-1])
        for family in e.c.KITS:
            for group,cell in result[family].items():
                self.assertEqual(cell['starts'],992 if group=='both' else 496)
                self.assertEqual(cell['actors']['ordinary']['reordered_minus_original_pp'],[0.,0.])
                s = cell['actors']['specialist']
                self.assertEqual(s['reordered_minus_original_pp'],[-100.,0.])
                self.assertEqual(s['ordinary']['relative_reorder_pp'],[-100.,0.])
                self.assertAlmostEqual(s['ordinary']['total_pp'][0],-500/6)
                for phase,expected in zip(e.PHASES,[50/6,-250/6,-50],strict=True):
                    self.assertAlmostEqual(s['ordinary']['phase_pp'][phase][0],expected)

    def test_slot_or_ability(self):
        report = e.contrasts(self.batches)
        for family,(kit,_) in e.c.KITS.items():
            actors = report[family]['both']['actors']
            for ability in kit:
                ordinary = actors['ordinary']['ability_buttons'][str(ability)]
                specialist = actors['specialist']['ability_buttons'][str(ability)]
                for slot in range(3):
                    self.assertEqual(ordinary[slot]['mean_game_pct'],[100.*(ability==kit[0]),0.])
                    self.assertEqual(specialist[slot]['minus_slot0_pp'],[100.*(slot==1),0.])
                    self.assertEqual(specialist[slot]['games'],1984)
                    self.assertEqual(specialist[slot]['held'],specialist[slot]['decisions']*(slot==1))

    def test_unpaired_or_duplicated_order(self):
        for batches in (self.batches[1:],self.batches+self.batches[:1]):
            with self.assertRaises(AssertionError):
                e.contrasts(batches)
        first = self.batches[0][-1][0]
        old = first['seed']
        first['seed'] = 0
        try:
            with self.assertRaises(AssertionError):
                e.contrasts(self.batches)
        finally:
            first['seed'] = old


if __name__=='__main__':
    unittest.main()
