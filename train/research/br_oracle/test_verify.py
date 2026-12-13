"""Synthetic only. Build all 384 files locally, never inspect a study folder."""
from contextlib import redirect_stderr
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from io import StringIO
from math import sqrt
from pathlib import Path
from statistics import stdev
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import assignment as a
import verify as v


def fake_plan():
    actors = {k:[a.digest(k.encode()), a.digest((k+'-meta').encode())] for k in a.PATHS}
    spec = dict(protocol=v.PROTOCOL, trainer=a.TRAIN_PIN, gate=v.GATE, panel=a.fingerprint(),
                historical={k:actors[k] for k in ('base', *a.RIVALS)})
    parity = {x+'/'+y:dict(gate=v.GATE, device='cuda', a=actors[x], b=actors[y], seed=key,
                           rows=31744, steps_per_seat=64, max_abs=0.) for x,y,key in a.PROBES}
    return dict(spec=spec, pin=a.digest(a.canonical(spec)), models=actors, parity=parity)


def game(task, label, opts, outcome, t):
    n = (t+3)//4
    row = dict(task, seed_base=opts['seed_base'], outcome=outcome, ticks=t,
               draw_kind='both-dead' if outcome == 'draw' else None,
               behavior=dict(decisions=n,free_a=n-1,latched_a=1,free_b=1,latched_b=n-1))
    for field, key in (('a','pilot'), ('b','rival')):
        row[field] = str(v.ROOT/a.PATHS[label[key]])
    return row


def synthetic_files(folder):
    stream = sha256()
    blocks = {}
    for name, label, opts, tasks in a.batches():
        unit = a.SEEDS.index(label['seed'])
        base = label['pilot'] == 'base'
        scored = label['rival'] in ('k2','r2')
        raw = bytearray()
        endings = []
        for task in tasks:
            m, seat, i = task['map'], task['side'], task['pair']
            if scored:
                win = not base and label['block'] in (0,1,6,7) and not seat and m < 120-12*unit
                winner, tick = ('a' if win else 'draw'), (600 if base else 601)
            else:
                winner, tick = ('a' if base else 'b'), 6960
            raw += a.canonical(game(task, label, opts, winner, tick))
            endings.append(winner)
            world = [m, task['seed'], opts['a_kits'][i], opts['b_kits'][i]]
            stream.update(a.canonical(dict(label, map=m, seat=seat, fixture=a.digest(a.canonical(world)),
                                           score={'a':1.,'b':0.,'draw':.5}[winner], ticks=tick,
                                           timeout=False, sudden_death=not scored)))
        (folder/(name+'.jsonl')).write_bytes(raw)
        blocks[name] = dict(sha256=a.digest(raw), games=248, pairs=124, delay_a=0, delay_b=0,
                            wins=endings.count('a'), losses=endings.count('b'), draws=endings.count('draw'))
    return blocks, stream.hexdigest()


def expected_summary(plan, receipt_hash, stream):
    # Closed forms from the construction, not reductions over raw files or oracle score code.
    units, gaps, primary = {}, [], []
    for i, seed in enumerate(a.SEEDS):
        threshold = 120-12*i
        g = f'g{seed}'
        tags = {'primary':(5952,8), 'random':(2976,4), 'authored':(2976,4), 'matched':(1984,8),
                'seat0':(2976,8), 'seat1':(2976,0), 'k2':(2976,4), 'r2':(2976,4),
                'lineage':(1984,None), '70b':(992,None), 's2':(992,None)}
        counts, deltas = {}, {}
        for tag,(n,factor) in tags.items():
            kin = factor is None
            gain = F(-1) if kin else F(threshold*factor,2*n)
            counts[tag] = {}
            for actor in ('base',g):
                if kin:
                    wins, losses = (n,0) if actor == 'base' else (0,n)
                    ticks = 6960
                else:
                    wins, losses = (0 if actor == 'base' else factor*threshold), 0
                    ticks = 600 if actor == 'base' else 601
                rate = (n+wins-losses)/(2*n)
                counts[tag][actor] = dict(games=n, wins=wins, losses=losses, draws=n-wins-losses,
                    late=n if kin else 0, timeouts=0, mean_ticks=float(ticks), score=rate,
                    late_as_draw=.5 if kin else rate, late_rate=float(kin), timeout_rate=0.)
            deltas[tag] = dict(score=float(gain), late_as_draw=0. if kin else float(gain),
                               late_rate=0., timeout_rate=0.)
        gaps.append(-1-F(threshold,496))
        primary.append(F(threshold,1488))
        early = {k:dict(starts=5952,wins=0,losses=0,draws=5952 if k=='base' else 0) for k in ('base',g)}
        units[str(seed)] = dict(counts=counts, deltas=deltas, primary_through_600=early)
    pooled = {}
    for tag,(n,factor) in tags.items():
        d = -1. if factor is None else 90*factor/(2*n)
        pooled[tag] = dict(score=d, late_as_draw=max(0.,d), late_rate=0., timeout_rate=0.)
    mu, sd = 90/1488, stdev(primary)
    width = 2.0150483733330233*sd/sqrt(6)
    guards = dict.fromkeys('lower signs late_as_draw k2_positive r2_positive k2_late k2_timeout '
                           'r2_late r2_timeout 70b_late 70b_timeout s2_late s2_timeout'.split(), True)
    return dict(protocol=v.PROTOCOL, pin=plan['pin'], receipt_sha256=receipt_hash,
        scored_sha256=stream, games=95232, worlds=8928, by_seed=units, differences=pooled,
        lineage_minus_matched=dict(mean=float(-1-F(90,496)), units=list(map(float,gaps))),
        decision=dict(mean=mu, sd=sd, positive=6, all_six=True, lower95=mu-width, upper95=mu+width,
                      late_as_draw=mu, checks=guards, replicated=True, below_margin=False, review_mix=True))


class Offline(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(a.TASK.size,36)
        self.assertEqual(a.fingerprint()['schedule_sha256'], a.SCHEDULE)
        with patch.dict(a.WRITERS, {'k2':48}):
            self.assertNotEqual(a.fingerprint()['schedule_sha256'], a.SCHEDULE)

    def test_cli_requires_pin_before_looking_at_files(self):
        with patch.object(v,'verify',side_effect=AssertionError), redirect_stderr(StringIO()):
            for args in ([], ['--summary-sha256','xyz'], ['--summary-sha256','A'*64]):
                with patch.object(sys,'argv',['verify.py',*args]), self.assertRaises(SystemExit):
                    v.main()

    def test_json(self):
        for line in (b'{"x":1,"x":1}', b'NaN', b'Infinity', b'1e9999'):
            with self.assertRaises(ValueError):
                v.parse(line)

    def test_guards(self):
        rates = {r:dict(score=F(1,100),late_rate=F(1,20),timeout_rate=F(1,100)) for r in a.RIVALS}
        rates['primary'] = dict(late_as_draw=F(1,100))
        def check(*vals):
            return v.decision([F(x,100) for x in vals], rates)
        self.assertTrue(check(*([2]*6))['review_mix'])
        self.assertTrue(check(*([1]*6))['below_margin'])
        self.assertFalse(check(*([1]*6))['review_mix'])
        self.assertTrue(check(0,5,5,5,5,5)['replicated'])
        self.assertFalse(check(0,0,5,5,5,5)['replicated'])
        self.assertFalse(check(1,1,1,1,1,50)['checks']['lower'])
        rates['primary']['late_as_draw'] = 0
        rates['r2']['score'] = 0
        rates['s2']['late_rate'] += F(1,100000)
        rates['70b']['timeout_rate'] += F(1,100000)
        bad = check(*([3]*6))
        self.assertFalse(bad['replicated'])
        self.assertEqual({k for k,x in bad['checks'].items() if not x},
                         {'late_as_draw','r2_positive','s2_late','70b_timeout'})

    def test_time_boundaries(self):
        cell = v.np.array([[1,6959],[-1,6960],[0,10800],[1,10799]])
        totals, rates = v.summarize(cell)
        self.assertEqual((totals['late'],totals['timeouts']), (3,1))
        self.assertEqual(rates,dict(score=F(5,8), late_as_draw=F(5,8), late_rate=F(3,4),
                                    timeout_rate=F(1,4)))
        cell[3,0] = -1
        self.assertEqual(v.summarize(cell)[1]['score'], F(3,8))
        self.assertEqual(v.summarize(cell)[1]['late_as_draw'], F(5,8))

    def test_raw_faults(self):
        _, label, opts, tasks = next(a.batches())
        rows = [game(t, label, opts, 'draw', 10800) for t in tasks]
        for row in rows:
            row['draw_kind'] = 'timeout'
        def decode(batch):
            return v.decode(b''.join(map(a.canonical,batch)),label,opts,tasks,sha256())
        self.assertEqual(decode(rows)[1]['draws'],248)
        for changes in ({'side':False}, {'a':'other'}, {'seed':0}, {'a_kit':[1,1,1]}, {'kits':[2]*6},
                        {'ticks':10799}, {'ticks':True}, {'outcome':'b'}, {'draw_kind':'neither-won'},
                        {'behavior':dict(rows[0]['behavior'], latched_b=1)},
                        {'behavior':dict(rows[0]['behavior'], free_b=True)}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                decode([rows[0] | changes, *rows[1:]])
        for batch in (rows[:-1], rows+[rows[0]], list(reversed(rows))):
            with self.assertRaises(ValueError):
                decode(batch)

    def test_roster(self):
        plan = fake_plan()
        with patch.object(v, 'PANEL_PIN', plan['pin']):
            with self.assertRaisesRegex(ValueError,'endpoint'):
                v.roster(plan, '0'*64)
            for path, bad in ((('parity','base/k2','seed'),0), (('parity','base/k2','max_abs'),0),
                              (('models','base'),plan['models']['r2']), (('models','g27579'),['x','y']),
                              (('spec','gate'),'different')):
                copy = deepcopy(plan)
                obj = copy
                for field in path[:-1]:
                    obj = obj[field]
                obj[path[-1]] = bad
                with self.assertRaises(ValueError):
                    v.roster(copy, None)

    def test_whole_archive(self):
        plan = fake_plan()
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp, patch.object(v,'PANEL_PIN',plan['pin']):
            folder = Path(tmp)
            def write(name, obj):
                data = a.canonical(obj)
                (folder/(name+'.json')).write_bytes(data)
                return a.digest(data)
            allocation = write('plan',plan)
            blocks, stream = synthetic_files(folder)
            receipt = write('receipt',dict(allocation=allocation,blocks=blocks))
            truth = expected_summary(plan, receipt, stream)
            pin = write('summary', truth)
            endpoints = a.digest(a.canonical({str(s):plan['models'][f'g{s}'] for s in a.SEEDS}))
            result = v.verify(folder,pin,endpoints)
            self.assertTrue(result['endpoints_externally_bound'])
            self.assertTrue(result['decision']['review_mix'])
            self.assertEqual(result['lineage_minus_matched']['mean'],float(-1-F(90,496)))
            forged = deepcopy(truth)
            forged['decision']['replicated'] = False
            bad = write('summary',forged)
            with self.assertRaisesRegex(ValueError, 'digest mismatch: summary'):
                v.verify(folder,pin)
            with self.assertRaisesRegex(ValueError, 'summary not reproduced'):
                v.verify(folder,bad)
            write('summary',truth)
            junk = folder/'extra.jsonl'
            junk.touch()
            with self.assertRaisesRegex(ValueError,'inventory'):
                v.verify(folder,pin)
            junk.unlink()
            first = folder/(next(iter(blocks))+'.jsonl')
            first.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'digest mismatch: .*jsonl'):
                v.verify(folder,pin)
            (folder/'receipt.json').write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError,'digest mismatch: receipt'):
                v.verify(folder,pin)


if __name__ == '__main__':
    unittest.main()
