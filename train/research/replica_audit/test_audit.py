"""Synthetic ledgers only. No private run reads, native calls or file outputs."""
import unittest

import audit as a


def sample(panel):
    rows, key = [], {}
    for f in panel:
        for side in (0, 1):
            u = a.uniform(f['seed'], 0, side)
            for arm in ['UDR', 'DRU'][side]:
                token = f'{len(rows):032x}'
                key[token] = arm
                # D wins; R and U lose. D alone reaches the cutoff in seat 0.
                win = arm == 'D'
                ticks = 6960 if win and side == 0 else 6959
                pick = (1 if u != 1 else 2) if win else u if arm == 'U' else 0
                searched = int(arm != 'R')
                rows.append(dict(id=token, seed=f['seed'], level=f['level'], opponent=f['opponent'], side=side,
                                 kits=[f['mine'], f['theirs']][::1-2*side], prefix_ok=True, delay=0,
                                 ticks=ticks, flags=5, decisions=1740, score=float(win), player_flags=[2, 0][::1 if win != side else -1],
                                 eligible=1, triggers=searched, overrides=int(pick != 0), choices=[[0, pick]]*searched,
                                 history=str(pick)*64, rollouts=4*searched, steps=24*searched, terminals=0,
                                 rival_forwards=3480, forward_rows=3480+48*searched, overflow=0, shadow_overflow=0,
                                 activated=[0]*3, requested=[0]*3, kills=0, deaths=0))
    return rows, key


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.panel = a.fixtures()
        self.rows, self.key = sample(self.panel)

    def test_panel(self):
        self.assertEqual([a.uniform(a.BASE, i, 0) for i in range(8)], [2, 1, 1, 3, 3, 1, 2, 0])
        self.assertEqual(sum(len(set(f['mine'])) < 3 for f in self.panel[1::2]), 20)
        data = a.check(self.panel, self.rows, self.key)
        report = a.report(*data)
        self.assertEqual((report['screen'], report['stall_guard']), ('replicated', 'caution'))
        du = report['all']['effects']['D-U']
        self.assertEqual(du['score']['ci95'], [1, 1])
        self.assertEqual(du['cutoff_draw']['delta'], .75)
        self.assertEqual(sum(v['contribution'] for v in du['first_split'].values()), 1)
        self.assertEqual(du['better_equal_worse'], [992, 0, 0])
        # Tie D-U with D-R still positive; preserve in-memory ledger consistency.
        for j in range(0, len(self.rows), 3):
            t = {self.key[r['id']]: r for r in self.rows[j:j+3]}
            t['U'].update(score=1., player_flags=t['D']['player_flags'])
            if not t['U']['overrides']:
                t['R'].update(score=1., player_flags=t['D']['player_flags'])
        report = a.report(*a.check(self.panel, self.rows, self.key))
        self.assertGreater(report['all']['effects']['D-R']['score']['ci95'][0], 0)
        self.assertEqual(report['screen'], 'not established')

    def test_clusters_and_cutoff(self):
        # Eight improvements on just one map: whole-map resampling must include zero.
        for r in self.rows:
            if self.key[r['id']] == 'D' and r['level'] != 0:
                r.update(score=0., player_flags=r['player_flags'][::-1])
        report = a.report(*a.check(self.panel, self.rows, self.key))
        dr = report['all']['effects']['D-R']
        self.assertEqual(dr['score']['delta'], 1/124)
        self.assertEqual(dr['score']['ci95'][0], 0)
        self.assertEqual(report['screen'], 'not established')
        # All D wins, but all arms reach exactly 6,960: cutoff erases the win.
        self.rows, self.key = sample(self.panel)
        for r in self.rows:
            r['ticks'] = 6960
        report = a.report(*a.check(self.panel, self.rows, self.key))
        self.assertEqual((report['screen'], report['stall_guard']), ('not established', 'clear'))

    def test_coverage_and_corruption(self):
        with self.assertRaises(AssertionError):
            a.check(self.panel, self.rows[:-3], self.key)
        for j, change in [(0, dict(choices=[[0, 3]])), (1, dict(choices=[[1, 1]])),
                          (1, dict(level=124)), (1, dict(opponent='other')), (1, dict(side=1)),
                          (1, dict(steps=23, forward_rows=3526)), (1, dict(score=.5)),
                          (2, dict(delay=9)), (2, dict(flags=7))]:
            row = self.rows[j]
            self.rows[j] = dict(row, **change)
            with self.assertRaises(AssertionError, msg=change):
                a.check(self.panel, self.rows, self.key)
            self.rows[j] = row

    def test_timeout_and_same_menu(self):
        u, d, r = self.rows[:3]
        timeout = dict(r, flags=7, ticks=10800, decisions=2700, rival_forwards=5400, forward_rows=5400, score=.5)
        self.assertEqual(a.check_row(timeout, self.panel[0], 0, 'R').tolist(), [1, 1, 2, 2])
        same = dict(u, id=d['id'])
        self.assertEqual(a.common_prefix(dict(R=r, D=same, U=u)), 'identical')
        with self.assertRaises(AssertionError):
            a.common_prefix(dict(R=r, D=dict(same, kills=1), U=u))


if __name__ == '__main__':
    unittest.main()
