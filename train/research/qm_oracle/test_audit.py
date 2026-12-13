"""Made-up reservations, no simulator, real receipt or model files."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from math import sqrt
from pathlib import Path
import tempfile
import unittest

import audit as q


def fake_id(name):
    return sha256(str(name).encode()).hexdigest()


def clean_counts(n, wins):
    # The clean fixture has no draws, late decisions, or overflows.
    return dict(games=n, wins=wins, losses=n-wins, draws=0,
                through_600=dict(starts=n, wins=wins, losses=n-wins, draws=0),
                sd_games=0, cutoff_games=0, timeouts=0, overflow_games=0, overflow_lines=0,
                max_first_overflow=None, points=wins/n, sd_draw=wins/n,
                cutoff_draw=wins/n, overflow_loss=wins/n)


def clean_summary():
    # Unit i wins both legs on maps 0 .. 69+2i; map counts have sample variance 14.
    mu, sigma = 75/124, sqrt(14)/124
    width = 2.570581835636305 * sigma / sqrt(6)
    return dict(primary=dict(points=mu, unit_sd=sigma, lower95=mu-width, upper95=mu+width,
                             df=5, positive_units=6), pooled=clean_counts(1488, 900),
                units=[dict(seed=s, **clean_counts(248, 140+4*i)) for i, s in enumerate(q.UNITS)],
                seats=[dict(seat=i, **clean_counts(744, 450)) for i in (0, 1)],
                pair_counts=[294, 0, 0, 0, 450],
                checks=dict(lower95_positive=True, five_positive=True,
                            sd_draw_positive=True, cutoff_draw_positive=True),
                positive_signal=True, promotion=False, limit=q.LIMIT)


def synthetic():
    actors = {str(k): [fake_id(k), fake_id(f'{k}-metadata')] for k in ['base', *q.UNITS]}
    schedules = q.assignments()

    def record(row, control=False):
        a = actors['base'][0]
        b = a if control else actors[str(row['seed'])][0]
        other = row['seat'] == 1
        g_wins = row['level'] < 70 + 2*q.UNITS.index(row['seed'])
        left = control or g_wins != other
        return dict(row=row, actors=[a, b] if other else [b, a], events=[[], []], warnings=[],
                    game=dict(ticks=600, sd_tick=None, timeout=False, won=[left, not left],
                              trace=fake_id('control') if control else q.digest(row),
                              overflow_lines=0, max_first_overflow=None))

    spec = dict(protocol='QM01', inputs={}, actors=actors, base_d0_metadata=fake_id('D0'),
                closure=fake_id('closure'), schedule=q.ASSIGNMENT['score'], smoke=q.ASSIGNMENT['smoke'],
                environment={}, python='fixture', numpy='fixture')
    plan = dict(spec=spec, pin=q.digest(spec), invocation='a'*32, smoke_sha256=None)
    smoke = dict(plan=plan, pilot=list(map(record, schedules['smoke'])),
                 controls=[record(r, True) for r in schedules['smoke'][:2]])
    release = q.Release(plan['pin'], q.digest(smoke), plan['invocation'], 'b'*32)
    scored = deepcopy(smoke)
    scored['plan'].update(invocation=release.scored_id, smoke_sha256=release.smoke_sha)
    scored.update(records=list(map(record, schedules['score'])), summary=clean_summary())
    return release, smoke, scored


class AuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = synthetic()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dirs = [Path(temp.name)/k for k in ('smoke', 'scored')]
        for folder in self.dirs:
            folder.mkdir()
        self.ref, self.smoke, self.scored = deepcopy(self.fixture)
        self.rows = self.scored['records']

    def publish(self):
        for directory, obj in zip(self.dirs, (self.smoke, self.scored)):
            (directory/'plan.json').write_bytes(q.canonical(obj['plan']))
            (directory/'receipt.json').write_bytes(q.canonical(obj))
        return q.digest(self.scored)

    def run_audit(self):
        return q.audit(*self.dirs, self.publish(), release=self.ref)

    def test_hand_calculated(self):
        report = self.run_audit()
        expected = clean_summary()
        observed = report['summary']
        for k in ('unit_sd', 'lower95', 'upper95'):
            self.assertAlmostEqual(observed['primary'].pop(k), expected['primary'].pop(k), delta=1e-15)
        self.assertEqual(observed, expected)
        self.assertEqual(report['disclosures']['distinct_traces'], 1488)
        self.assertEqual(report['disclosures']['observed_channels']['B']['decisions_implied'], 223200)

    def test_release_cannot_be_replaced_by_supplied_plan(self):
        with self.assertRaisesRegex(ValueError, 'spec pin'):
            q.audit(*self.dirs, self.publish())

    def test_seals(self):
        for pin in ('', 'f'*64):
            with self.subTest(pin=pin), self.assertRaisesRegex(ValueError, 'SHA-256|seal mismatch'):
                self.publish()
                q.audit(*self.dirs, pin, release=self.ref)
        self.smoke['pilot'][0]['game']['trace'] = fake_id('edited')
        with self.assertRaisesRegex(ValueError, 'seal mismatch'):
            self.run_audit()

    def test_missing_publication(self):
        sha = self.publish()
        (self.dirs[1]/'receipt.json').unlink()
        with self.assertRaisesRegex(ValueError, 'regular file'):
            q.audit(*self.dirs, sha, release=self.ref)

    def test_plan_receipt_mismatch(self):
        self.scored['plan']['invocation'] = '1'*32
        sha = self.publish()
        (self.dirs[1]/'plan.json').write_bytes(q.canonical(self.fixture[2]['plan']))
        with self.assertRaisesRegex(ValueError, 'scored reservation'):
            q.audit(*self.dirs, sha, release=self.ref)

    def test_bad_reservations(self):
        for key, value, reason in [('invocation', '2'*32, 'invocation'),
                                   ('smoke_sha256', None, 'smoke reference'), ('pin', 'a'*64, 'spec pin')]:
            self.scored['plan'] = dict(self.fixture[2]['plan'], **{key: value})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, reason):
                self.run_audit()

    def test_duplicate_key_even_if_resealed(self):
        self.publish()
        path = self.dirs[1]/'receipt.json'
        raw = b'{"plan":null,' + path.read_bytes()[1:]
        path.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, 'noncanonical'):
            q.audit(*self.dirs, sha256(raw).hexdigest(), release=self.ref)

    def test_inconsistent_controls_even_if_resealed(self):
        self.smoke['controls'][1]['game']['trace'] = fake_id('bad physical trace')
        self.ref = replace(self.ref, smoke_sha=q.digest(self.smoke))
        self.scored['plan']['smoke_sha256'] = self.ref.smoke_sha
        self.scored['controls'] = self.smoke['controls']
        with self.assertRaisesRegex(ValueError, 'physical control'):
            self.run_audit()

    def test_repeated_smoke(self):
        self.scored['pilot'][0]['game']['ticks'] = 601
        with self.assertRaisesRegex(ValueError, 'repeated pilot'):
            self.run_audit()

    def test_duplicate_then_missing(self):
        self.rows[-1] = self.rows[0]
        with self.assertRaisesRegex(ValueError, 'assignment'):
            self.run_audit()
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            self.run_audit()

    def test_wrong_physical_seat(self):
        self.rows[1]['actors'].reverse()
        with self.assertRaisesRegex(ValueError, 'actor order'):
            self.run_audit()

    def test_reversed_winner(self):
        self.rows[1]['game']['won'].reverse()
        with self.assertRaisesRegex(ValueError, 'primary'):
            self.run_audit()

    def test_score_tampering(self):
        for path, value in [(('positive_signal',), False), (('promotion',), True),
                            (('checks', 'five_positive'), 1), (('primary', 'lower95'), .56),
                            (('seats', 1, 'wins'), 1), (('pair_counts', 0), 99)]:
            obj = deepcopy(clean_summary())
            target = obj
            for k in path[:-1]:
                target = target[k]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                q.match_summary(obj, clean_summary())

    def test_channel_disclosures_and_draws(self):
        a, b, c, d, e = self.rows[:5]
        a['game'].update(ticks=6960, overflow_lines=2, max_first_overflow=49)
        a.update(warnings=[[49, 4, 0], [43, 33, 0]], events=[[[0, 48, 0], [6956, 1, 0]], [[0, 0, 32]]])
        b['game'].update(ticks=6959, sd_tick=6959, overflow_lines=1, max_first_overflow=4)
        b.update(warnings=[[4, 4, 25]])  # no slot channel
        c['game'].update(ticks=10800, sd_tick=6962, timeout=True)
        d['game']['won'] = [True, True]
        e['game']['won'] = [False, False]
        self.scored['summary'] = q.reconstruct(self.rows)
        report = self.run_audit()
        x, y = report['summary']['pooled'], report['disclosures']
        self.assertEqual((x['wins'], x['losses'], x['draws']), (897, 588, 3))
        self.assertEqual(x['through_600'], dict(starts=1488, wins=895, losses=588, draws=2))
        self.assertEqual((x['sd_draw'], x['cutoff_draw'], x['overflow_loss']),
                         (898/1488, 898/1488, 896.5/1488))
        self.assertEqual((x['overflow_games'], x['overflow_lines'], x['max_first_overflow']), (2, 3, 49))
        for field in ('sd_only', 'cutoff_only', 'both_true_non_timeout', 'both_false_non_timeout',
                      'timeout_with_winner_bit', 'warned_without_channel_events'):
            self.assertEqual(y[field], 1)
        channels = y['observed_channels']
        self.assertEqual(channels['G']['entities'], dict(nonzero=2, saturated=1, max_capped_drop=48))
        self.assertEqual(channels['B']['slimes'], dict(nonzero=1, saturated=1, max_capped_drop=32))

    def test_strict_gates(self):
        for r in self.rows:
            # Each seat always wins in one leg of every pair; G exactly ties overall.
            r['game']['won'] = [True, False]
        tied = q.reconstruct(self.rows)
        self.assertEqual(tied['pair_counts'], [0, 0, 744, 0, 0])
        self.assertFalse(any(tied['checks'].values()))
        for r in self.rows:
            r['game'].update(won=[r['row']['seat'] == i for i in range(2)], ticks=6960)
        late = q.reconstruct(self.rows)
        self.assertFalse(late['positive_signal'])
        self.assertEqual([k for k, v in late['checks'].items() if not v], ['cutoff_draw_positive'])

    def test_four_positive_units_not_enough(self):
        for r in self.rows:
            if r['row']['seed'] in q.UNITS[-2:]:
                r['game']['won'] = [False, False]
        summary = q.reconstruct(self.rows)
        self.assertFalse(summary['positive_signal'])
        self.assertEqual([k for k, v in summary['checks'].items() if not v], ['five_positive'])

    def test_malformed_row(self):
        sample = self.rows[0]
        actors = {k: v[0] for k, v in self.scored['plan']['spec']['actors'].items()}
        for section, key, value in [('row', 'seat', False), ('row', 'world', 1),
                                    ('row', 'kits', [[2]*3, [3]*3]), ('game', 'ticks', True),
                                    ('game', 'won', [0, 1]), ('game', 'sd_tick', 601),
                                    ('game', 'trace', 'z'*64), ('game', 'overflow_lines', False),
                                    ('game', 'max_first_overflow', 0), ('game', 'timeout', True)]:
            bad = deepcopy(sample)
            bad[section][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                q.validate([bad], [sample['row']], actors, 'score')

    def test_one_warning_cannot_cover_both_actors(self):
        sample = self.rows[0]
        sample['game'].update(overflow_lines=1, max_first_overflow=49)
        sample.update(warnings=[[49, 2, 0]], events=[[[0, 1, 0]], [[4, 1, 0]]])
        self.scored['summary'] = q.reconstruct(self.rows)
        with self.assertRaisesRegex(ValueError, 'missing actor warning'):
            self.run_audit()

    def test_warning_and_event_errors(self):
        sample = self.rows[1]
        actors = {k: v[0] for k, v in self.scored['plan']['spec']['actors'].items()}
        bad = deepcopy(sample)
        bad['game'].update(overflow_lines=1, max_first_overflow=49)
        bad['warnings'] = [[49, 0, 0]]
        for history in ([[600, 1, 0]], [[1, 1, 0]], [[0, 49, 0]], [[0, 0, 33]], [[0, 0, 0]],
                        [[4, 1, 0], [4, 1, 0]], [[0, True, 0]], [[-4, 1, 0]]):
            bad['events'][1] = history
            with self.subTest(history=history), self.assertRaises(ValueError):
                q.validate([bad], [sample['row']], actors, 'score')
        bad['events'][1] = []
        for warnings in ([[48, 32, 24]], [[49, True, 0]], [[50, 0, 0]], [], [[49, 0, 0]]*3):
            bad['warnings'] = warnings
            with self.subTest(warnings=warnings), self.assertRaises(ValueError):
                q.validate([bad], [sample['row']], actors, 'score')


if __name__ == '__main__':
    unittest.main()
