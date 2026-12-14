"""Independent KQ02 assignment, task encoding, scores and nomination. Closed panels only."""
from collections import defaultdict
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import random
import struct
import sys

import numpy as np

from check_qualify import KITS, POOL, ROOT, sha, validate

HERE = Path(__file__).resolve().parent
TRAIN = '4b0da1f4e5e1bc5babaf5e578fb270a43507938a022d26719b6fe014b94ecbc9'
ALLOCATION = 'a52592d7a971ff89e2f3d13cffbae6d0832b64542dfa497d5212fe732ee88834'
FIXED = {
    'founder': ('br01/broad_27579/train/checkpoints/policy-491520000.bin',
                'a94f2e175e499111c58d8885290db774782f38d150fb833cdaaafbb019e3d9e5',
                '180165ae969890ec7bc1bf2f91bdb53ca4ca07ecc4e497c8ead19d5ce719b41f'),
    'dc': ('dc01/broad_12881/train/checkpoints/policy-491520000.bin',
           '591ea901d70bfb0120737d22cdd45093d7754329a025a390cba006b01bc0b7f8',
           'b7011cef9ce4b043cdc323db4225f2dd0553f3876fa1ed461e7409233a40f6c3'),
    'r2': ('benchmarks/R2-s7211/policy-666697728.bin',
           '73df1a5a270786d78d347422422810e4a14ba41f5f55d506e2a1c6587599c900',
           '9d08b4ba566df96ee0207ecf66298d34833f4467d2f075e47070e12345403e3f'),
}
ARMS = ('roll', 'bow', 'joint', 'tilted', 'ordinary')
REFS = ('founder', 'ordinary', 'joint', 'tilted')
ORDERS = {f: list(permutations(kit)) for f, (kit, _) in KITS.items()}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def exclusions():
    """The same 128 opposing triples occur twice each in KS03 and KS04."""
    rng = random.Random('KS03:opposing')
    enemies = [counter for _, counter in KITS.values()]
    return {tuple(sorted(x)) for x in enemies + [rng.choices(POOL, k=3) for _ in range(96)]}


def fixtures():
    exclude = exclusions()
    targets = {tuple(sorted(kit)) for kit, _ in KITS.values()}
    for i, family in enumerate((*KITS, 'other')):
        partition = np.random.default_rng(624100000+i).permutation(124).reshape(4, 31)
        for block in range(4 if family in KITS else 8):
            rival = ('dc', 'r2')[block % 2]
            base = 624000000 + 1000*(10*i+block)
            maps = np.random.default_rng(base ^ 0x5a5a5a5a).permutation(124).tolist()
            rng = np.random.default_rng(base)

            def sample(banned):
                while True:
                    x = rng.choice(POOL, 3).tolist()
                    if tuple(sorted(x)) not in banned:
                        return x

            if family in KITS:
                counters = set(partition[block])
                enemies = [KITS[family][1] if m in counters else sample(exclude) for m in maps]
                learners = [[list(order)]*124 for order in ORDERS[family]]
            else:
                draws = [(sample(targets), sample(exclude)) for _ in maps]
                learners = [[a for a, _ in draws]]
                enemies = [b for _, b in draws]
            for order, kits in enumerate(learners):
                for pilot in (*REFS, family) if family in KITS else REFS:
                    rows = [dict(seed_base=base, pair=j, seed=base+j, map=m, side=side,
                                 a_kit=a.copy(), kits=b+a if side else a+b)
                            for j, (m, a, b) in enumerate(zip(maps, kits, enemies, strict=True))
                            for side in (0, 1)]
                    yield f'{family}_{block}_{order}_{pilot}', family, pilot, rival, rows


def task(name, family, pilot, rival, rows):
    """Pack GpuEvalTask independently. The two writer masks follow their physical seats."""
    packed = sha256()
    for x in rows:
        writers = [112, 48 if rival=='r2' else 112]
        if x['side']:
            writers.reverse()
        packed.update(struct.pack('<III7B9xii', x['seed'], x['map'], 10800,
                                  x['side'], *x['kits'], *writers))
    settings = dict(seed_base=rows[0]['seed_base'], maps=list(range(124)), pairs=124,
                    a_kits=[x['a_kit'] for x in rows[::2]], b_kits=[x['kits'][3:] for x in rows[::2]],
                    swap_kits=False, max_ticks=10800, n_slots=248, n_threads=10, use_bf16=False,
                    temp_a=[1.]*3, temp_b=[1.]*3, delay_a=0, delay_b=0)
    return [name, family, pilot, rival, settings, packed.hexdigest()]


def nominate(groups, family):
    top = max(('joint', 'tilted', 'specialist'), key=lambda p: groups[family][p]['score'])
    cell = groups[family][top]
    gain, half = cell['minus_pp']['founder']

    def delta(label):
        return groups[family+'/'+label][top]['minus_pp']['founder'][0]

    if (gain > half and cell['minus_pp']['ordinary'][0] >= 3 and
            cell['late_minus_pp']['founder'][0] > 0 and
            min(map(delta, ('dc', 'r2', 'seat0', 'seat1', 'random'))) > 0 and
            min(delta(f'order{i}') for i in range(6)) >= -5):
        return top
    return None


def summarize(cell):
    # Every reported cell has exactly equal support on every map, even counter-only.
    keys = list(cell['founder'])
    ids = np.array([k[0] for k in keys])
    n = len(keys)
    per_map = np.bincount(ids, minlength=124)
    assert len(per_map)==124 and np.all(per_map==n/124)
    totals, ordinary, recoded = {}, {}, {}
    for pilot, games in cell.items():
        assert games.keys()==cell['founder'].keys()
        ticks = np.array([games[k][0] for k in keys])
        labels = np.array([games[k][1] for k in keys])
        early, late = ticks<=600, ticks>=6960
        stats = dict(games=n, timeouts=int((ticks==10800).sum()), late=int(late.sum()))
        for name, z in [('wins', 1), ('losses', -1), ('draws', 0)]:
            mask = labels==z
            stats[name] = int(mask.sum())
            stats['early_'+name] = int((mask & early).sum())
            stats['late_'+name] = int((mask & late).sum())
        clean = np.where(late, 0, labels)
        stats.update(score=float((n+labels.sum())/(2*n)), late_as_draw=float((n+clean.sum())/(2*n)))
        totals[pilot] = stats
        ordinary[pilot] = np.bincount(ids, weights=labels)
        recoded[pilot] = np.bincount(ids, weights=clean)
    for pilot, stats in totals.items():
        for key, scores in [('minus_pp', ordinary), ('late_minus_pp', recoded)]:
            stats[key] = {}
            for ref in REFS:
                diff = 50*(scores[pilot]-scores[ref])
                stats[key][ref] = [float(diff.sum()/n), float(1.96*(diff/per_map).std(ddof=1)/np.sqrt(124))]
    return totals


def reconstruct(batches):
    cells = defaultdict(lambda: defaultdict(dict))
    for family, pilot, rival, rows in batches:
        player = 'specialist' if pilot in KITS else pilot
        for x in rows:
            side = x['side']
            labels = [family, f'{family}/{rival}', f'{family}/seat{side}']
            if family in KITS:
                order = ORDERS[family].index(tuple(x['a_kit']))
                enemy = x['kits'][:3] if side else x['kits'][3:]
                category = 'counter' if enemy==KITS[family][1] else 'random'
                labels += ['combined', f'{family}/order{order}', f'{family}/{category}']
            key = (x['map'], x['seed'], side, rival, tuple(x['kits']))
            value = (x['ticks'], {'a':1, 'b':-1, 'draw':0}[x['outcome']])
            for label in labels:
                bucket = cells[label][player]
                assert key not in bucket
                bucket[key] = value
    groups = {label:summarize(cell) for label, cell in cells.items()}
    assert len(groups)==32
    for family, n in (('combined',11904), ('roll',5952), ('bow',5952), ('other',1984)):
        assert set(groups[family])==set(REFS) | ({'specialist'} if family!='other' else set())
        assert all(x['games']==n for x in groups[family].values())
    return dict(groups=groups, nominations={f:nominate(groups, f) for f in KITS})


def compare(report, expected):
    assert report.keys()==expected.keys() and report['nominations']==expected['nominations']
    assert report['groups'].keys()==expected['groups'].keys()
    for label, cell in expected['groups'].items():
        actual = report['groups'][label]
        assert actual.keys()==cell.keys()
        for pilot, stats in cell.items():
            assert actual[pilot].keys()==stats.keys()
            for key, value in stats.items():
                got = actual[pilot][key]
                if key in ('minus_pp', 'late_minus_pp'):
                    assert got.keys()==value.keys()
                    for ref, delta in value.items():
                        assert len(got[ref])==2 and all(abs(a-b)<1e-10 for a,b in zip(got[ref],delta,strict=True)), (
                            label,pilot,key,ref,got[ref],delta)
                else:
                    assert got==value, (label,pilot,key,got,value)


def load(path):
    def unique(entries):
        result = dict(entries)
        assert len(entries)==len(result)
        return result
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def actor_ids(seal):
    """Bind every actor to the independent baseline pins or a KS04 final receipt."""
    folder = ROOT/'ks04'
    assert sha(folder/'complete.json')==seal
    close = load(folder/'complete.json')
    assert close['allocation']==sha(folder/'plan.json')==ALLOCATION
    allocation = load(folder/'plan.json')
    assert sha256(canonical(allocation['spec'])+b'\n').hexdigest()==allocation['pin']==TRAIN
    assert set(close['records'])==set(ARMS)
    ids = {k:[w,m] for k,(_,w,m) in FIXED.items()}
    paths = {k:str(ROOT/v[0]) for k,v in FIXED.items()}
    for arm in ARMS:
        path = folder/arm
        assert sha(path/'receipt.json')==close['records'][arm]
        record = load(path/'receipt.json')
        steps = (5000 if arm in KITS else 10000)*24576
        assert record['pin']==TRAIN and record['seed']==127813 and record['initial']['sha256']==ids['founder'][0]
        assert record['learner_steps']==steps==record['updates']*24576
        for filename, digest in record['outputs'].items():
            assert sha(path/filename)==digest
        paths[arm] = str(path/'train/checkpoints'/f'policy-{steps*2:09d}.bin')
        assert record['path']==paths[arm]
        ids[arm] = [record['endpoint'][k] for k in ('sha256','metadata_sha256')]
    assert len({v[0] for v in ids.values()})==8
    for k,path in paths.items():
        assert ids[k]==[sha(Path(path+s)) for s in ('','.json')]
        assert load(Path(path+'.json'))['weights_sha256']==ids[k][0]
    return paths,ids


def verify_plan(plan, receipt, seal, pin):
    assert sha256(canonical(plan)).hexdigest()==receipt['pin']==pin
    assert plan['ks']==seal and plan['kc']==TRAIN
    for group in ('inputs','files'):
        assert plan[group] and all(sha(HERE.parents[2]/k)==v for k,v in plan[group].items())
    assert plan['numpy']==np.__version__
    paths,ids = actor_ids(seal)
    assert paths==plan['paths'] and ids==plan['models']
    probes = [[actor,'founder',624500000+i*1000] for i,actor in enumerate((*FIXED,*ARMS))]
    assert probes==plan['pilots']
    for (a,b,seed),row in zip(probes,receipt['parity'],strict=True):
        steps = row['steps_per_seat']
        assert type(steps) is int and 2<=steps<=64
        assert row==dict(a=ids[a],b=ids[b],gate='strided-fp32-exact-v1',seed=seed,device='cuda',
                         steps_per_seat=steps,rows=496*steps,max_abs=0.)


def verify_batches(folder, plan, receipt):
    assert len(receipt['games'])==272
    assert set(receipt['games'])=={x.stem for x in folder.glob('*.jsonl')}
    for expected,entry in zip(fixtures(),plan['tasks'],strict=True):
        # Re-derive both the explicit fixture and the byte stream sent to native code.
        name,family,pilot,rival,scheduled = expected
        assert canonical(task(*expected))==canonical(entry), name
        raw = (folder/(name+'.jsonl')).read_bytes()
        rows = validate(raw,scheduled,plan['paths'][pilot],plan['paths'][rival],receipt['games'][name])
        for row,want in zip(rows,scheduled,strict=True):
            assert canonical({k:row[k] for k in want})==canonical(want)
            behavior = row['behavior']
            assert all(type(behavior[k]) is int and behavior[k]>=0
                       for k in ('decisions','free_a','latched_a','free_b','latched_b'))
        yield family,pilot,rival,rows


def main(seal,pin,receipt_hash):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('Use a CPU process with assertions enabled')
    folder = ROOT/'kq02'
    assert (folder/'score.json').is_file() and sha(folder/'receipt.json')==receipt_hash
    plan,receipt = load(folder/'plan.json'),load(folder/'receipt.json')
    verify_plan(plan,receipt,seal,pin)
    expected = reconstruct(verify_batches(folder,plan,receipt))
    compare(load(folder/'score.json'),expected)
    assert sha(folder/'receipt.json')==receipt_hash and load(folder/'plan.json')==plan
    print('Verified 272 batches, 67,456 games, 32 groups and teacher nominations.')
    print(expected['nominations'])


if __name__=='__main__':
    main(*sys.argv[1:])
