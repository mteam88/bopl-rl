"""SC01: freeze, smoke, play to closure, then verify and describe paired worlds."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REF = HERE.parent/'script_reference'
ART = ROOT/'native/artifacts/rl'
MODEL = ART/'v5_h512_142b/v5-142b-ema.bin'
SIDECAR = Path(str(MODEL)+'.json')
WEIGHTS = 'b6b0a6a1cec4583362f06882bb050e659df44fb906c8c564279be111e09c2e1e'
META = 'e91f1a1152d2cdce13b6c0950aeaf4fc1465be657d8cffef100521318ac5009f'
REFERENCE = '9a075c402702ba5db721ac065e7f501e6fcafe5cd0f3212322e46265ebde5b33'
CAP, LATE, CHUNK = 10800, 6960, 3
OUT = HERE/'.trial'


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(p):
    return digest(p.read_bytes())


def guard():
    if not __debug__:
        raise RuntimeError('Assertions required')
    assert os.sched_getaffinity(0) == {5} and os.nice(0) == 19
    assert len(os.listdir('/proc/self/task')) == 1 and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(os.environ[k+'_NUM_THREADS'] == '1' for k in ('OPENBLAS','OMP','MKL','RAYON','NUMEXPR'))
    assert shutil.disk_usage(HERE).free > 20 * 2**30
    for p in (ROOT, ART, HERE.parent, HERE, REF, OUT, MODEL.parent, ART/'script_compare',
              ART/'human_reps', ART/'human_reps/mac_human', ART/'defense01/gate', ART/'horizon01/panel'):
        assert not (p/'PAUSE').exists(), f'paused: {p}'


def guard_inputs():
    assert sha(REF/'report.json') == REFERENCE
    assert sha(MODEL) == WEIGHTS and sha(SIDECAR) == META
    for p, v in json.loads((REF/'report.json').read_text())['hashes'].items():
        assert sha(ROOT/p) == v, p


def worker(cmd, data=None):
    guard()
    return json.loads(subprocess.run([sys.executable, '-B', str(HERE/'engine.py'), cmd], check=True,
                                     input=canonical(data), stdout=subprocess.PIPE, timeout=300).stdout)


def freeze(labels=False):
    guard()
    guard_inputs()
    data = worker('labels' if labels else 'manifest')
    tasks = data['tasks']
    plan = dict(name='SC01', worlds=65, draws_per_world=4, cap=CAP, late=LATE,
                fixtures=digest(canonical(tasks)), human_labels=data['labels_digest'],
                weights=WEIGHTS, sidecar=META, sidecar_d0=data['sidecar_d0'], reference=REFERENCE,
                python=sys.version, code={p:sha(HERE/p) for p in ('run.sh','run.py','engine.py','test_run.py','README.md')})
    if labels:
        assert digest(canonical(data['labels'])) == plan['human_labels']
    return digest(canonical(plan)), plan, tasks, data.get('labels')


def validate(tasks, rows):
    expected = [(t['id'], seed) for t in tasks for seed in t['p1_seeds']]
    assert len(expected) == len(set(expected)) == len(rows) == len(tasks)*4
    for r, (key, seed) in zip(rows, expected):
        assert set(r) == {'id','seed','flags','ticks','wins','decisions','trace'}
        assert (r['id'],r['seed']) == (key,seed) and type(r['seed']) is int
        assert all(type(r[k]) is int for k in ('ticks','flags','decisions'))
        assert 0 < r['ticks'] <= CAP and r['decisions'] == (r['ticks']+3)//4
        assert r['flags'] == (7 if r['ticks'] == CAP else 5)
        assert type(r['wins']) is list and len(r['wins']) == 2 and all(type(x) is bool for x in r['wins']) and not all(r['wins'])
        assert len(r['trace']) == 64 and bytes.fromhex(r['trace']).hex() == r['trace']


def write(path, raw):
    with path.open('xb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())


def receipt(pin, raw, tasks):
    rows = [json.loads(line) for line in raw.splitlines()]
    validate(tasks, rows)
    assert raw == b''.join(map(canonical, rows))
    return dict(pin=pin, fixtures=digest(canonical(tasks)), raw_sha256=digest(raw), games=len(rows))


def read_closed(folder, pin, plan, tasks):
    assert digest(canonical(plan)) == pin and digest(canonical(tasks)) == plan['fixtures']
    assert (folder/'plan.json').read_bytes() == canonical(plan)
    assert (folder/'fixtures.json').read_bytes() == canonical(tasks)
    closed = (folder/'closed.json').read_bytes()
    raw = (folder/'raw.jsonl').read_bytes()
    assert closed == canonical(receipt(pin, raw, tasks))
    return [json.loads(line) for line in raw.splitlines()], json.loads(closed)


def run(pin, plan, tasks):
    guard()
    OUT.mkdir(mode=0o700)  # no overwrite or automatic resume after partial runs
    write(OUT/'plan.json', canonical(plan))
    write(OUT/'fixtures.json', canonical(tasks))
    rows = []
    for i in range(0, len(tasks), CHUNK):
        part = tasks[i:i+CHUNK]
        block = worker('play', dict(pin=pin, index=i, tasks=part))
        validate(part, block)
        rows.extend(block)
    guard()
    assert freeze()[:3] == (pin, plan, tasks)
    raw = b''.join(map(canonical, rows))
    closed = receipt(pin, raw, tasks)
    write(OUT/'raw.jsonl', raw)
    assert sha(OUT/'raw.jsonl') == closed['raw_sha256']
    guard()
    write(OUT/'closed.json', canonical(closed))
    assert read_closed(OUT, pin, plan, tasks)[1] == closed
    return closed


def metrics(ticks, winner):
    if ticks == CAP:
        winner = 'draw'
    score = {'a':1, 'b':0, 'draw':0.5}[winner]
    return dict(win=int(winner=='a'), draw=int(winner=='draw'), loss=int(winner=='b'),
                score=score, late=int(ticks>=LATE), timeout=int(ticks==CAP),
                late_as_draw=0.5 if ticks>=LATE else score)


def average(items):
    return {key:sum(x[key] for x in items)/len(items) for key in items[0]}


def summarize(tasks, rows, labels):
    validate(tasks, rows)
    assert len(labels) == len(tasks) and len({t['id'] for t in tasks}) == len(tasks)
    groups = defaultdict(list)
    for i, (t, label) in enumerate(zip(tasks, labels)):
        assert label['id'] == t['id'] and 0 < label['ticks'] < CAP and label['winner'] in ('a','b')
        human = metrics(label['ticks'], label['winner'])
        samples = [metrics(r['ticks'], 'a' if r['wins'][0] else 'b' if r['wins'][1] else 'draw')
                   for r in rows[4*i:4*i+4]]
        bot = average(samples)
        world = dict(human=human, bot=bot, delta={k:bot[k]-human[k] for k in human})
        for group in ('all', 'session/'+str(t['session']), 'script/'+t['script']):
            groups[group].append(world)
    result = {}
    for name, worlds in groups.items():
        agg = {k:average([w[k] for w in worlds]) for k in ('human','bot','delta')}
        counts = {who:{k:sum(w[who][k] for w in worlds)*n for k in ('win','draw','loss','late','timeout')}
                  for who,n in (('human',1),('bot',4))}
        result[name] = dict(worlds=len(worlds), counts=counts, rates=agg)
    return result


def main():
    guard()
    assert not any(k.startswith('BOPL_') for k in os.environ)
    argv = sys.argv[1:]
    if argv == ['test']:
        sys.modules['run'] = sys.modules[__name__]
        import test_run, unittest
        unittest.main(module=test_run, argv=[sys.argv[0]])
        return
    pin, plan, tasks, _ = freeze()
    if argv == ['pin']:
        result = dict(pin=pin, plan=plan)
    elif argv == ['smoke']:
        result = dict(pin=pin, smoke=worker('smoke', tasks))
    elif argv == ['run','--pin',pin]:
        result = run(pin, plan, tasks)
    elif argv == ['analyze','--pin',pin]:
        rows, closed = read_closed(OUT, pin, plan, tasks)
        assert len(rows) == 260
        verified, check, again, labels = freeze(labels=True)
        assert (verified, check, again) == (pin, plan, tasks)
        result = dict(closure=closed, description='Descriptive paired worlds only, not head-to-head.',
                      groups=summarize(tasks, rows, labels))
        guard()
        assert read_closed(OUT, pin, plan, tasks) == (rows, closed)
    else:
        raise SystemExit('Usage: run.sh pin | test | smoke | {run,analyze} --pin APPROVED_SHA256')
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
