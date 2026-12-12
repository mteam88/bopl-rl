"""Invented Mx01 outcomes. No paths, checkpoints, GPU imports, or real scores."""
from itertools import product
import json
import unittest

if __package__:
    from . import score as s
else:
    import score as s


def panel():
    for i, (seed, cell, b, m) in enumerate(product((14017, 14273), ('iid', 'same', 'external', 'stress'),
                                                range(4), range(124))):
        for seat, arm in product((0, 1), ('ordinary', 'mirror', 'base')):
            yield dict(arm=arm, seed=seed, cell=cell, block=b, map=m, seat=seat, fixture=f'{i:064x}',
                       score=.5, ticks=6959, timeout=False)


def against_ordinary(rows):
    return s.score(rows)['contrasts']['mirror_minus_ordinary']


def failed(c):
    return {k for k, v in c['checks'].items() if not v}


class TestScore(unittest.TestCase):
    def test_cluster_interval_balanced_and_order_invariant(self):
        rows = list(panel())
        for r in rows:
            if r['arm'] == 'base':
                r['score'] = 0
            elif r['arm'] == 'mirror' and r['map'] < 62:
                r['score'] = 1
        report = s.score(iter(rows))
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), s.score(reversed(rows)))
        self.assertEqual(report['games'], 23808)
        self.assertEqual(report['eligible'], {'mirror': True, 'ordinary': True})
        self.assertEqual(report['arms']['base']['losses'], 7936)
        self.assertEqual(report['arms']['mirror']['wins'], 3968)
        self.assertEqual(report['arms']['ordinary']['draws'], 7936)
        c = report['contrasts']['mirror_minus_ordinary']
        self.assertEqual(c['map_deltas'], [.5]*62 + [0.]*62)
        self.assertEqual(c['bottom_maps'], list(range(62, 75)))
        self.assertEqual(c['bottom_delta'], 0)
        self.assertEqual(c['delta'], .25)
        half = 2.39397979981851 * .25 / 123**.5
        self.assertAlmostEqual(c['simultaneous_ci'][0], .25-half)
        self.assertAlmostEqual(c['simultaneous_ci'][1], .25+half)

    def test_base_and_active_control_both_mandatory(self):
        for loser, ordinary_eligible in (('ordinary', False), ('base', True)):
            rows = list(panel())
            for r in rows:
                if r['arm'] == loser:
                    r['score'] = 0
            report = s.score(rows)
            self.assertEqual(report['eligible'], {'mirror': False, 'ordinary': ordinary_eligible})
            self.assertTrue(report['contrasts']['mirror_minus_'+loser]['passed'])
            tie = report['contrasts']['mirror_minus_'+('base' if loser == 'ordinary' else 'ordinary')]
            self.assertEqual(tie['simultaneous_ci'], [0., 0.])
            self.assertFalse(tie['passed'])

    def test_no_promotion_from_one_seed_or_one_format(self):
        for key, value, veto in [('seed', 14017, 'positive_both_seeds'), ('cell', 'same', 'nonmirror_positive'),
                                 ('cell', 'external', 'same_positive')]:
            rows = list(panel())
            for r in rows:
                if r['arm'] == 'mirror' and r[key] == value:
                    r['score'] = 1
            c = against_ordinary(rows)
            self.assertEqual(failed(c), {veto, 'transfer_positive'} if value == 'same' else {veto})
            self.assertEqual(c['by_seed']['14273']['score'], 0 if key == 'seed' else .125)

    def test_familiar_opponent_only_veto(self):
        rows = list(panel())
        for r in rows:
            if r['arm'] == 'mirror' and r['cell'] in ('iid', 'same'):
                r['score'] = 1
        c = against_ordinary(rows)
        self.assertGreater(c['nonmirror_delta'], 0)
        self.assertEqual(c['transfer_delta'], 0)
        self.assertEqual(failed(c), {'transfer_positive'})

    def test_late_proxy_boundary_and_late_only_veto(self):
        rows = list(panel())
        for r in rows:
            if r['seat'] == 1:
                r.update(ticks=6960, score=1 if r['arm'] == 'mirror' else .5)
        report = s.score(rows)
        c = report['contrasts']['mirror_minus_ordinary']
        self.assertEqual(c['delta'], .25)
        self.assertEqual(c['late_as_draw_delta'], 0)
        self.assertEqual(failed(c), {'late_as_draw_positive'})
        self.assertEqual(report['arms']['mirror']['by_seat']['0']['late'], 0)
        self.assertEqual(report['arms']['mirror']['by_seat']['1']['late'], 3968)

    def test_cell_score_and_stall_limits_are_not_pooled(self):
        # 1,984 legs per cell: 3% = 59.52 points; 5% = 99.2 legs; 1% = 19.84 legs.
        for excess in (0, 1):
            rows = list(panel())
            idx = dict.fromkeys(s.CELLS, 0)
            for r in rows:
                if r['arm'] != 'mirror':
                    continue
                cell = r['cell']
                i = idx[cell]
                idx[cell] += 1
                if cell == 'iid':
                    r['score'] = 0 if i < 119+excess else .5
                elif cell == 'external' and i < 99+excess:
                    r['ticks'] = 6960
                elif cell == 'stress' and i < 19+excess:
                    r.update(ticks=10800, timeout=True)
                else:
                    r['score'] = 1
            report = s.score(rows)
            c = report['contrasts']['mirror_minus_ordinary']
            self.assertEqual(failed(c), {'cell_score_floor', 'cell_late_cap', 'cell_timeout_cap'} if excess else set())
            self.assertLess(c['late_rate_delta'], .05)
            self.assertLess(c['timeout_rate_delta'], .01)
            foes = report['arms']['mirror']['stress_foes']
            self.assertEqual(foes['close-brawl']['timeouts'], 19+excess)
            self.assertEqual(foes['magnet-pull']['timeouts'], 0)

    def test_margin_and_map_uncertainty_can_each_block(self):
        for wins, spread, expected in [(317, True, {'lift_2pp'}), (318, True, set()), (318, False, {'positive_lower'})]:
            rows = list(panel())
            ms = [r for r in rows if r['arm'] == 'mirror']
            # One layer of all maps, both seeds, all cells, then the next; or concentrate in the first maps.
            ms.sort(key=lambda r: ((r['block'], r['seat'], r['map']) if spread else (r['map'],)))
            for r in ms[:wins]:
                r['score'] = 1
            c = against_ordinary(rows)
            self.assertEqual(c['delta'], wins / (2*7936))
            self.assertEqual(failed(c), expected)

    def test_pairing_and_coverage_required(self):
        rows = list(panel())
        for case, pattern in ((rows[:-1], 'incomplete'), ([rows[0], rows[0]], 'duplicate leg'),
                              ([rows[0], dict(rows[1], fixture='a'*64)], 'unpaired fixture'),
                              ([rows[0], dict(rows[3], fixture='b'*64)], 'unpaired fixture')):
            with self.assertRaisesRegex(ValueError, pattern):
                s.score(case)
        for r in rows[6:12]:
            r['fixture'] = rows[0]['fixture']
        with self.assertRaisesRegex(ValueError, 'fixture reused'):
            s.score(rows)

    def test_bad_fields_rejected_before_aggregation(self):
        r = next(panel())
        for change in (dict(extra=0), dict(seed=True), dict(seed=14273.), dict(seed=0), dict(map=124),
                       dict(seat=False), dict(seat=-1), dict(block=4), dict(block=1.), dict(cell='same '),
                       dict(arm='test'), dict(fixture='A'*64), dict(fixture='f'*63), dict(fixture='z'*64),
                       dict(fixture='a'*64+'\n'), dict(fixture=None), dict(score=False), dict(score=.3),
                       dict(score=float('nan')), dict(score=float('inf')), dict(score='0'), dict(ticks=True),
                       dict(ticks=0), dict(ticks=10801), dict(timeout=0), dict(timeout=True), dict(ticks=10800),
                       dict(ticks=10800, timeout=True, score=1)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'row 1'):
                s.score([dict(r, **change)])
        for obj in (None, {k: v for k, v in r.items() if k != 'fixture'}):
            with self.assertRaisesRegex(ValueError, 'schema'):
                s.score([obj])


if __name__ == '__main__':
    unittest.main()
