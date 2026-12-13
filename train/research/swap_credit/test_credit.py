"""No trainer imports or simulation. See README for CPU-only test command."""
import ast
import os
from pathlib import Path
import random
import shutil
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TRAIN = ROOT/'train'
RL = ROOT/'native/artifacts/rl'
INCLUDE = RL/'dependencies/PufferLib-42f70d6932c30ac977736f861006809c50168ba9/src'
BANKS = [range(1, 128, 4), range(3, 128, 4)]


def guard():
    for d in (ROOT, TRAIN, HERE.parent, HERE, ROOT/'native', RL.parent, RL):
        if (d/'PAUSE').exists():
            raise RuntimeError(f'paused: {d}')
    if (os.sched_getaffinity(0) != {7} or os.nice(0) != 19 or not sys.dont_write_bytecode
            or os.environ.get('CUDA_VISIBLE_DEVICES') != '' or any(os.environ.get(k) != '1'
            for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS'))):
        raise RuntimeError('use the pinned CPU-only command in README')


def build(tmp):
    # Use the production overlay, not an accidental copy of pristine vecenv.h.
    shutil.copyfile(INCLUDE/'vecenv.h', tmp/'vecenv.h')
    text = (TRAIN/'pufferlib-bopl.patch').read_bytes()
    start = text.index(b'diff -ruN pristine-src/vecenv.h puffer-overlay/vecenv.h\n')
    patch = text[start:].split(b'\ndiff -ruN ', 1)[0].rstrip(b'\n') + b'\n'
    subprocess.run(['patch', '-F0', '--batch', '--forward', 'vecenv.h'], cwd=tmp,
                   input=patch, check=True, timeout=10)
    subprocess.run(['cc', '-O1', '-ffunction-sections', '-fdata-sections', '-Wl,--gc-sections',
                    '-I', TRAIN, '-I', ROOT/'sim/abi', '-I', tmp, '-I', INCLUDE,
                    HERE/'oracle.c', '-pthread', '-lm', '-o', tmp/'oracle'], cwd=tmp,
                   check=True, timeout=30)


def functions(path, names, **context):
    # Don't import the PufferLib training package or its optional dependencies.
    tree = ast.parse(path.read_text())
    tree.body = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in names]
    if {x.name for x in tree.body} != set(names):
        raise RuntimeError('production function missing')
    exec(compile(tree, str(path), 'exec'), context)
    return SimpleNamespace(**context)


def f32(value):
    return struct.unpack('f', struct.pack('f', value))[0]


class Credit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        guard()
        tmp = tempfile.TemporaryDirectory(dir='/tmp', prefix='swap-credit-')
        cls.addClassCleanup(tmp.cleanup)
        cls.tmp = Path(tmp.name)
        build(cls.tmp)
        cls.prod = functions(TRAIN/'native_selfplay.py', ['credit', 'step', 'scores', '_entry', '_wld'],
                             _NEW={}, pfsp=functions(ROOT/'league/pfsp.py', ['score']))

    def setUp(self):
        guard()
        self.p = subprocess.Popen([self.tmp/'oracle'], cwd=self.tmp, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True)
        self.addCleanup(self.close)
        self.pool = dict(snapshot_interval=0, pool=[dict(path=k) for k in ('base', 'other')],
                         banks=[dict(cur_opp_path='base', pending_opp_path=k, num_hist_envs=32,
                                     hist_n=0, hist_wins=0, hist_draws=0, epoch_armed=599)
                                for k in ('other', 'base')])
        self.ledger = {k: dict(games=0, wins=0, draws=0) for k in ('base', 'other')}
        self.calls = []
        self.total = [0, 0, 0]
        self.skip = set()

    def close(self):
        self.p.stdin.close()
        self.p.stdout.close()
        try:
            self.assertEqual(self.p.wait(timeout=3), 0)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
            raise

    def ask(self, cmd):
        guard()
        print(cmd, file=self.p.stdin, flush=True)
        reply = self.p.stdout.readline().strip()
        self.assertTrue(reply, 'native oracle exited early')
        return reply

    def count_aligned(self, trainer, tag, reset):
        n = int(self.ask(f'A {tag} {reset}'))
        self.calls.append(('count', tag, reset, n))
        if reset:
            self.skip.update(BANKS[tag-1])
        return n

    def load_frozen_bank(self, trainer, bank, path):
        self.calls.append(('load', bank, path))  # never open a checkpoint

    def swap(self):
        self.prod.step(SimpleNamespace(global_step=12345), self, self.pool, self.ledger, 600)
        self.assertEqual(self.calls[-6:], [('count',1,0,32), ('load',0,'other'), ('count',1,1,32),
                                           ('count',2,0,32), ('load',1,'base'), ('count',2,1,32)])
        self.assertEqual([self.count_aligned(None, t, 0) for t in (0,1,2)], [64,0,0])
        for bank in self.pool['banks']:
            self.assertEqual([bank[k] for k in ('hist_n','hist_wins','hist_draws')], [0,0,0])

    def window(self, schedule):
        # Independent oracle: per worker drop the first event after reset, not
        # the first nonempty global window or all its events. W / L / draws.
        obs = [[0,0,0] for _ in BANKS]
        learners = wins = historical = hist_wins = 0
        for i, result in schedule:
            if i%2 == 0:
                learners += 2
                wins += result in 'WL'
                continue
            learners += 1
            wins += result == 'W'
            historical += 1
            hist_wins += result == 'W'
            if i in self.skip:
                self.skip.remove(i)
            else:
                obs[(i//2)%2][{'W':0, 'L':1, 'M':2, 'T':2}[result]] += 1
        line = self.ask(' '.join(f'F {i} {r}' for i,r in schedule) + ' D')
        flat = {k:float(v) for k,v in (p.split('=') for p in line.split())}
        for j,(k,v) in enumerate(zip(('matches','episodes','wins'), (len(schedule),learners,wins))):
            self.total[j] += v
            self.assertEqual(flat.pop(k), self.total[j])
        n = 2*len(schedule)
        if not n:
            self.assertEqual(flat,{})
        else:
            self.assertEqual(flat['env/n'], n)
            for key,count in [('learner_episodes',learners),('learner_wins',wins),
                              ('historical_episodes',historical),('historical_wins',hist_wins)]:
                self.assertEqual(flat['env/'+key], f32(count/n))
        expected = {}
        for b,(w,l,d) in enumerate(obs):
            if w+l+d:
                for key,count in [('n',w+l+d), ('score',w), ('decided',w+l)]:
                    expected[f'env/hist_{key}_bank_{b}'] = f32(count/n)
        self.assertEqual({k:v for k,v in flat.items() if k.startswith('env/hist_')}, expected)
        old = [row.copy() for row in self.pool['banks']]
        ledger = {k:row.copy() for k,row in self.ledger.items()}
        self.prod.credit(self.pool, flat, self.ledger)
        for b,(w,l,d) in enumerate(obs):
            bank = self.pool['banks'][b]
            row = ledger[bank['cur_opp_path']]
            for key,stat,count in [('games','hist_n',w+l+d),('wins','hist_wins',w),('draws','hist_draws',d)]:
                self.assertEqual(bank[stat]-old[b][stat], count)
                row[key] += count
            self.assertEqual(self.count_aligned(None,b+1,0), 32-len(self.skip.intersection(BANKS[b])))
        self.assertEqual(self.ledger,ledger)
        return obs

    def test_delay_table_with_nonzero_fallback(self):
        self.assertEqual(self.ask('R'), 'ok')
        self.window([(i,'L') for i in range(128)])
        self.swap()
        self.assertEqual(self.ask('R'), 'ok')
        self.window([(i,'W') for i in range(128)])

    def test_complete_cohort(self):
        self.window([(i,'W') for i in range(128)])
        self.assertEqual(self.ledger['base']['games'],64)
        self.swap()
        self.assertEqual(self.window([(i,'L') for i in range(128)]), [[0,0,0],[0,0,0]])
        self.window([])
        self.window([(i,'W' if i%4 == 1 else 'M') for i in range(1,128,2)])
        self.assertEqual(self.ledger,dict(base=dict(games=96,wins=64,draws=32),
                                          other=dict(games=32,wins=32,draws=0)))

    def test_staggered_first_and_multiple_finishes(self):
        self.swap()
        self.window([])
        self.window([(2,'M'), (4,'L')])
        self.assertEqual(self.window([(1,'W'), (3,'T'), (1,'L'), (1,'M'), (3,'W'), (1,'T')]),
                         [[0,1,2],[1,0,0]])
        self.window([])
        self.assertEqual(self.window([(5,'L'),(7,'M'),(3,'T'),(1,'W')]), [[1,0,0],[0,0,1]])
        self.assertEqual(self.prod.scores(self.pool,self.ledger), {'other':.5,'base':.75})

    def test_tag_selectivity_and_pending(self):
        self.assertEqual(self.count_aligned(None,1,1),32)
        self.window([(i,'W') for i in range(128) if i!=125])
        self.assertEqual(self.ledger['base']['games'],32)
        self.prod.step(SimpleNamespace(global_step=12345), self, self.pool, self.ledger, 600)
        self.assertEqual(self.calls[-4:], [('count',1,0,31), ('count',2,0,32),
                                           ('load',1,'base'), ('count',2,1,32)])
        self.assertEqual(self.window([(125,'W'),(1,'T'),(3,'W'),(3,'M')]),[[0,0,1],[0,0,1]])

    def test_unfinished_decisions_and_physical_seats(self):
        self.swap()
        seats = self.ask('S')
        for workers in BANKS:
            self.assertEqual({seats[i] for i in workers}, {'0','1'})
        # No terminal on any worker; no log, and reading it can't restore alignment.
        unfinished = ' '.join(f'F {i} N' for i in range(128))
        self.assertEqual(self.ask(unfinished+' D'), 'matches=0 episodes=0 wins=0')
        self.assertEqual([self.count_aligned(None,t,0) for t in (1,2)], [0,0])
        self.window([(i,'W') for i in range(1,128,2)])
        seats = self.ask('S')
        for workers in BANKS:
            self.assertEqual({seats[i] for i in workers}, {'0','1'})
        self.assertEqual(self.window([(i,'W') for i in range(1,128,2)]), [[32,0,0],[32,0,0]])

    def test_many_irregular_windows(self):
        rng = random.Random(7286)
        self.swap()
        for j in range(100):
            if j and j%13==0:
                self.count_aligned(None,rng.choice([1,2]),1)  # direct reset, not a policy swap
            self.window([(rng.randrange(128),rng.choice('WLMT')) for _ in range(rng.randrange(150))])

    def test_neither_bit_is_not_a_native_draw(self):
        # Not a claim the simulator can reach this synthetic outcome.
        flat = dict(p.split('=') for p in self.ask('F 1 X D').split())
        self.assertEqual([float(flat[f'env/hist_{k}_bank_0']) for k in ('n','score','decided')], [.5,0,.5])


if __name__ == '__main__':
    unittest.main()
