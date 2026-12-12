"""T02: fresh deals, same privileged q32 controller, ledger and analysis as T01."""
import argparse
from collections import Counter
import fcntl
import os
from pathlib import Path
import resource
import shutil
import signal
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'tactical'))
import rescue as t
import score_t01 as score

x = t.x.x
OUT = t.ART/'tactical02'
PARENT = 'efbb88f2a558e5ccb8c02bde374ee943cae9b643fd463f5388b57485adef870d'
BASE = 82561000
BLOCKS = (82561000, 82564000, 82568000, 82583000)
parent_plan = t.plan


def guard():
    assert os.sched_getaffinity(0) == {6} and os.nice(0) == 19 and len(os.listdir('/proc/self/task')) == 1
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['BOPL_RL_FORM_BODY'] == '0'
    assert t.environment.selected_game().resolve() == t.Q32.resolve()
    assert not OUT.is_symlink(), 'T02 output symlink'
    for d in [t.ROOT, HERE.parent, HERE, t.HERE, OUT, t.ART, *(t.ART/k for k in ('tactical01', 'horizon01',
            'teacher_screen01','defense01','response01','single01','mirror01','mirror01/panel','mature_duel01'))]:
        assert not (d/'PAUSE').exists(), f'paused: {d}'
    assert shutil.disk_usage(t.ART).free > 28 * 2**30
    assert int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0]) > 4*2**20


def deal(f):
    return f['level'], f['opponent'], tuple(f['mine']), tuple(f['theirs'])


def fixtures(prior):
    # Reject complete blocks only on exact ordered fixture collisions, before play.
    used = set(map(deal, prior))
    rows, accepted = [], []
    for base in range(BASE, BLOCKS[-1]+1, 1000):
        block = list(x.fixtures(base,124))
        keys = set(map(deal,block))
        assert len(keys) == len(block) == 248
        if used.isdisjoint(keys):
            used.update(keys)
            accepted.append(base)
            rows.extend(block)
    assert tuple(accepted) == BLOCKS and len(rows)*2 == t.N == 1984
    rng = x.np.random.default_rng([BASE,100])
    for f in rows:
        f['policy'] = int(rng.integers(1,2**32))
    for k in ('seed','policy'):
        ids = {f[k] for f in rows}
        assert len(ids) == len(rows) and ids.isdisjoint(f[k] for f in prior)
    assert Counter((f['level'],f['track']) for f in rows) == {
        (m,track): 4 for m in range(124) for track in ('generalist','stress')}
    return rows


def plan(lib):
    parent = parent_plan(lib)
    assert x.pin(parent) == PARENT, 'T01 input/kernel drift'
    old = x.lock(t.LIB)
    assert x.pin(old) == parent['x01']
    rows = fixtures(parent['fixtures'] + old['dev'] + old['test'])
    sources = {name: x.digest(HERE/name) for name in ('replica.py','start.sh','PLAN.md','test_replica.py')}
    return dict(parent, fixtures=rows, study='T02', parent=PARENT, base=BASE,
                blocks=list(BLOCKS), sources=sources, cpu=6, nice=19)


def execute(args, data, start):
    if args.mode == 'check':
        print(x.pin(data))
        return
    assert args.pin == x.pin(data), 'T02 input pin required'
    # Wire the frozen loop's output, per-game guard and end-of-run rehash.
    t.OUT, t.guard, t.plan = OUT, guard, plan
    if args.mode == 'verify':
        # Frozen verify requires a complete matching receipt before reading ledger.
        score.BASE = BASE
        return t.verify(data)
    assert not OUT.exists(), 'T02 already started'
    models = {k:t.x.r01.load(p,library=str(t.LIB))[0] for k,p in x.s.MODELS.items()}
    for m in models.values():
        assert t.x.r01.writer_ablation(m)==112 and m.aim_ar and m.aim_fourier==4 and not m.actflags
    os.environ['BOPL_RL_FORM_BODY'] = '0'
    guard()
    bundle = models, t.x.Proxy(models['candidate']), t.x.Menu(t.x.LIB), t.Forecast(args.lib)
    t.smoke(bundle)  # original off-panel fixture, tape and known digest
    score.BASE = BASE  # both pick validation and the map bootstrap use this namespace
    t.run(bundle,args.lib,data,start)


def main():
    start = time.process_time()
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('lib',type=Path)
    parser.add_argument('mode',choices=('check','run','verify'))
    parser.add_argument('--pin')
    args = parser.parse_args()
    budget = t.CAP if args.mode == 'run' else 240
    resource.setrlimit(resource.RLIMIT_CPU,(budget,budget))
    signal.alarm(2*budget)
    with tempfile.TemporaryDirectory() as tmp, open(__file__) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        t.environment.configure(Path(tmp),t.Q32)
        guard()
        data = plan(args.lib)
        execute(args, data, start)


if __name__ == '__main__':
    main()
