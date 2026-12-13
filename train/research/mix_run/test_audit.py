"""FM01 cold config capture and synthetic receipt fault injection; no device or study writes."""
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mix_design import units
from mix_run import audit, engine
from response import run as r


class Preflight(unittest.TestCase):
    def test_all_real_configs_before_native_allocation(self):
        expected = {}
        for short in (True, False):
            for arm, seed in units.jobs(short):
                job = engine.Job(arm, seed, short, HERE/f'{arm.lower()}_{seed}')
                expected[job.key] = job.contract()['config_sha256']
        done = subprocess.run([sys.executable, '-B', str(HERE/'resolve.py')], check=True, timeout=120,
                              stdout=subprocess.PIPE, env=dict(os.environ, PYTHONPATH=str(r.fp32.PRIVATE)))
        self.assertEqual(len(expected), 14)
        self.assertEqual(done.stdout, r.canonical(expected))

    def test_wrong_assignment(self):
        f, seed = units.jobs(False)[0]
        for args in [('G', seed, False), (f, seed, True), (f, units.CANARY, False), (f, seed, 0),
                     (f, float(seed), False), (f, 73413, True)]:
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, 'unassigned'):
                engine.Job(*args, HERE/f'{args[0].lower()}_{args[1]}')
        for dest in (Path(f'f_{seed}'), HERE/f'm_{seed}', HERE/'..'/f'f_{seed}'):
            with self.subTest(dest=dest), self.assertRaisesRegex(ValueError, 'path'):
                engine.Job(f, seed, False, dest)


@contextmanager
def damaged(path, offset, blob):
    with path.open('r+b') as file:
        file.seek(offset)
        start = file.tell()
        old = file.read(len(blob))
        file.seek(start)
        file.write(blob)
        file.flush()
        try:
            yield
        finally:
            file.seek(start)
            file.write(old)
            if len(old) < len(blob):
                file.truncate()


class Receipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mix_model import test_model as m
        m.Worker.setUpClass()
        cls.addClassCleanup(m.Worker.doClassCleanups)
        case = m.Worker()
        w = cls.w = case.simulate('M')
        if w.error:
            raise w.error
        parent = dict(case.identity, path=str(case.parent))
        for scope in (patch.object(r, 'GAME', case.h.game), patch.object(r, 'pins', return_value={'models': {'142b': parent}}),
                      patch.object(engine.Job, 'config', side_effect=lambda: deepcopy(w.config))):
            scope.start()
            cls.addClassCleanup(scope.stop)
        if audit.receipt(w.job, w.contract) != w.receipt:
            raise AssertionError('offline receipt differs')

    def check(self, reason):
        with self.assertRaisesRegex(ValueError, reason):
            audit.receipt(self.w.job, self.w.contract)

    @contextmanager
    def edit(self, path, mutate, index=0):
        clean = path.read_bytes()
        lines = clean.splitlines(keepends=True) if path.suffix == '.jsonl' else [clean]
        obj = json.loads(lines[index])
        mutate(obj)
        lines[index] = json.dumps(obj, sort_keys=True, separators=(',', ':')).encode() + b'\n'
        path.write_bytes(b''.join(lines))
        try:
            yield
        finally:
            path.write_bytes(clean)

    def test_record_drift(self):
        w = self.w
        pool = w.out/'pool/state.json'
        for path, index, edit, reason in (
                (pool, 0, lambda s: s['counts']['telemetry'].__setitem__(12, 0), 'final counters'),
                (pool, 0, lambda s: s['pool']['banks'][0].update(hist_n=1), 'bank totals'),
                (pool, 0, lambda s: s['ledger'][w.job.initial].update(games=s['counts']['matches']), 'historical ledger'),
                (pool, 0, lambda s: s.update(global_step=w.job.clocks['game_steps']), 'global_step'),
                (w.dest/'counts.jsonl', 33, lambda c: c.update(delays=[0,1]), 'live bank delay'),
                (w.dest/'counts.jsonl', 44, lambda c: c.update(learner_terminals=c['matches']), 'terminal ledger'),
                (w.out/'result.json', 0, lambda s: s.update(matches=1), 'result mismatch'),
                (Path(w.job.final+'.json'), 0, lambda s: s.update(step=w.job.clocks['learner_steps']), 'sidecar drift'),
                (w.dest/'witness.json', 0, lambda s: s.update(loads=[]), 'witness drift'),
                (w.out/'metrics.jsonl', 1, lambda s: s.update(native_agent_steps=s['step']), 'native_agent_steps')):
            with self.subTest(reason=reason), self.edit(path, edit, index):
                self.check(reason)
        self.assertEqual(audit.receipt(w.job, w.contract), w.receipt)

    def test_schedule_and_credit_mutations(self):
        w = self.w
        for change, reason in (
                (lambda s: s.update(entropy_coefficient=98.5), 'schedule: entropy_coefficient'),
                (lambda s: s.update(prio_beta=.2), 'schedule: prio_beta'),
                (lambda s: s.update(free_fraction=9999), 'free fraction'),
                (lambda s: s.update(style_scale=0.), 'style drift'),
                (lambda s: s['style'].update(scale=False), 'style drift'),
                (lambda s: s.update(script_assignments={'test':111}), 'scripts'),
                (lambda s: s['behavior']['totals'].update(episodes=-342), 'learner episode delta'),
                (lambda s: s['behavior']['totals'].update(episodes=s['matches']), 'learner episode delta'),
                (lambda s: s['pool']['entries'][0].update(games=-99), 'pool games'),
                (lambda s: s['pool']['banks'][0].update(draws=9000), 'impossible bank result'),
                (lambda s: s['pool']['banks'][0].update(draws=True), 'impossible bank result'),
                (lambda s: s['pool']['banks'][0].update(score=1.), 'inconsistent pool score')):
            with self.subTest(reason=reason), self.edit(w.out/'metrics.jsonl', change, -1):
                self.check(reason)
        for change, reason in (
                (lambda s: s['pool']['banks'][0].update(hist_wins=888888), 'bank outcome totals'),
                (lambda s: s['ledger'][w.job.initial].update(wins=2000000), 'historical ledger'),
                (lambda s: s['counts']['telemetry'].__setitem__(0, float('nan')), 'Out of range')):
            with self.subTest(reason=reason), self.edit(w.out/'pool/state.json', change):
                self.check(reason)
        self.assertEqual(audit.receipt(w.job, w.contract), w.receipt)

    def test_trailing_byte_and_rehashed_sidecar(self):
        path = Path(self.w.job.final)
        with damaged(path, path.stat().st_size, b'!'), self.edit(Path(str(path)+'.json'),
                lambda s: s.update(weights_sha256=r.digest(path))):
            self.check('checkpoint size')

    def test_zero_credit_and_draws(self):
        pool = dict(pfsp=dict(games=3), banks=[dict(games=0, draws=0, winrate=None, score=None),
                    dict(games=3, draws=1, winrate=1/3, score=.5)], winrate=1/3,
                    entries=[dict(name='self@0', step=0, learner_steps=0, games=3, winrate=1/3, score=.5)])
        self.assertEqual(audit.credit(pool, [0,3]), [(0,0,0),(3,1,1)])
        pool['banks'][1].update(winrate=1., draws=1)
        with self.assertRaisesRegex(ValueError, 'impossible bank result'):
            audit.credit(pool, [0,3])

    def test_binary_and_log_drift(self):
        w = self.w
        trace = w.dest/'deals.bin'
        momentum = Path(r.read(w.out/'pool/state.json')['momentum'])
        log = w.dest/'train.log'
        for path, offset, blob, reason in (
                (trace, 6*4, struct.pack('<i', 3), 'reset count'),
                (trace, trace.stat().st_size, b'!', 'extra boundary'),
                (momentum, 64, struct.pack('<f', float('nan')), 'optimizer values'),
                (momentum, momentum.stat().st_size-4, struct.pack('<f', 100.), 'minibatch count'),
                (log, log.read_bytes().index(b'64 of 80'), b'96 of 144', 'native geometry')):
            with self.subTest(reason=reason), damaged(path, offset, blob):
                self.check(reason)
        self.assertEqual(audit.receipt(w.job, w.contract), w.receipt)

    def test_packing_faults(self):
        w = self.w
        path = w.dest/'packing.bin'
        self.assertEqual(path.stat().st_size, 5200)
        for n, field, value, reason in (
                (1,8,24576,'counters'), (26,9,1,'counters'), (51,3,-1,'counters'),
                (37,6,221183,'capacity'), (53,2,368641,'capacity'), (2,4,73729,'capacity'),
                (37,2,1,'metric mismatch'), (100,7,0,'metric mismatch'), (101,0,0,'trace size')):
            with self.subTest(n=n, field=field), damaged(path, 52*(n-1)+4*field, struct.pack('<i',value)):
                self.check('packing '+reason)
        for change in (dict(set_overflow_updates=4), dict(set_cut=[0]*4), dict(set_cut_total=[1]*4),
                       dict(set_overflow=[0,0,1,0]), dict(set_overflow_total=[0,0,8050,0]), dict(set_rows=[2]*4)):
            with self.subTest(change=change), self.edit(w.out/'metrics.jsonl', lambda m:m.update(change), -1):
                self.check('packing metric mismatch')
        self.assertEqual(audit.receipt(w.job, w.contract), w.receipt)

    def test_packing_snapshot(self):
        path = self.w.dest/'packing.bin'
        with self.assertRaisesRegex(ValueError, 'packing trace'):
            audit.packing.replay(path, 0, [])
        real = audit.digest
        with patch.object(audit, 'digest', side_effect=lambda p: '0'*64 if p == path else real(p)):
            self.check('packing trace changed')

    def test_progress_pid_and_contract(self):
        w = self.w
        with self.assertRaisesRegex(ValueError, 'pid'):
            audit.progress(w.job, w.contract)(os.getpid()+1)
        with self.assertRaisesRegex(ValueError, 'contract drift'):
            audit.receipt(w.job, dict(w.contract, arm='F'))


if __name__ == '__main__':
    unittest.main()
