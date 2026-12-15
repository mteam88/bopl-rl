"""Reconstruct KC16 on CPU from sealed KS09 endpoints and a complete panel."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import check_kc11_fixtures as frozen
from check_kc09 import FIXED, check_parity, compare, task
from check_kc11_fixtures import c, exclusions

BASE = 647000000
COUNT = 1232
ACTORS = ('founder', 'ordinary', 'mixed', 'standard', 'kc05', 'student', 'prior', 'previous',
          'pair', 'blend', 'stdblend')
RIVALS = ('dc', 'k2')
ROOT = c.ROOT/'kc16'
KS = c.ROOT/'ks09'
CONTROL = c.ROOT/'kc16-controls'
TRAIN = 'f91c42dffbf6183f59550260d310be2b3830a079a3d132cd2b09930ed69f7fc4'
ALLOCATION = '3139478a99f83cdeaaef5ce2cf1099331def1b9daa9314b13d6cc0257690f862'
PRIOR = '19f524537b532a2a880306b5fd5e5801d9df64ead2be8620bf4dc3fd27959c1e'
RECEIPT = 'af2ee7d3b91b178b7c368baad03d4fd733a37d17c98868b4e0c37fbddd1aedb7'
SCORE = '7de22e181b32632696bf8f238a08b844529b849010b9359598d7d24244cb62ca'
SCHEDULE = '9892b7a4a0cbdf637eb6b83fb127b7f7357ba7e5edb3fea27b252fd9a4c5c586'
FILES = ('KC16.md', 'kc16.py', 'kc16_score.py', 'check_kc16.py', 'check_kc16_score.py',
         'kc16_phases.py', 'test_kc16.py', 'test_kc16_score.py', 'test_check_kc16.py',
         'test_check_kc16_score.py', 'test_kc16_phases.py')


def _bound(stream):
    # Never leak the changed assignment or the K2 writer to the frozen reader.
    while True:
        with patch.multiple(frozen, ACTORS=ACTORS, RIVALS=RIVALS, BASE=BASE, COUNT=COUNT, task=task):
            item = next(stream, None)
        if item is None:
            return
        yield item


def fixtures():
    return _bound(frozen.fixtures())


def batches(root, plan, receipt):
    return _bound(frozen.batches(root, plan, receipt))


def actors(previous, seal, files):
    assert c.sha(KS/'complete.json') == seal
    closure = c.load(KS/'complete.json')
    assert c.sha(KS/'plan.json') == closure['allocation'] == ALLOCATION
    allocation = c.load(KS/'plan.json')
    spec = allocation['spec']
    assert sha256(c.canonical(spec)+b'\n').hexdigest() == allocation['pin'] == TRAIN
    assert spec['protocol'] == 'KS09' and spec['proof']['kc15'] == RECEIPT and spec['score'] == SCORE
    assert set(closure['records']) == set(spec['tables']) == {'mixed', 'ordinary', 'standard'}
    assert spec['tables']['mixed'] == spec['tables']['standard']
    blocked = exclusions()
    assert len(blocked) == 290
    for table in spec['tables'].values():
        assert len(table) == 256 and all(tuple(sorted(row[3:])) in blocked for row in table)
    expected = dict(previous['files'])
    for name, digest in spec['sources'].items():
        assert expected.setdefault(name, digest) == digest
    for name in FILES:
        path = c.HERE/name
        expected[str(path.relative_to(c.HERE.parents[2]))] = c.sha(path)
    assert expected == files

    paths, ids = {}, {}
    for key, (relative, w, m) in FIXED.items():
        paths[key], ids[key] = str(c.ROOT/relative), [w, m]
        assert paths[key] == previous['paths'][key] and ids[key] == previous['models'][key]
    for key in ('founder', 'student', 'kc05', 'prior', 'previous', 'pair'):
        alias = 'mixed' if key == 'previous' else key
        paths[key], ids[key] = previous['paths'][alias], previous['models'][alias]
    for key, digest in closure['records'].items():
        path = KS/key/'receipt.json'
        assert c.sha(path) == digest
        rec = c.load(path)
        n = 688128000
        assert rec['learner_steps'] == n and rec['updates'] == 28000 and rec['physical_steps'] == 2*n
        assert rec['padded_steps'] == 3*n
        assert rec['pin'] == TRAIN and rec['seed'] == 165047 and rec['initial']['sha256'] == ids['founder'][0]
        paths[key] = str(KS/key/f'train/checkpoints/policy-{2*n}.bin')
        assert paths[key] == rec['path']
        side = c.load(Path(paths[key]+'.json'))
        assert side['step'] == 2*n and side['learner_steps'] == n
        config = side['config']
        native = config['native']['train']
        base_rate = 2e-5 if key == 'standard' else 3e-5
        assert config['seed'] == native['seed'] == 165047
        assert config['loadouts']['lineups'] == spec['tables'][key]
        assert native['learning_rate'] == base_rate and native['anneal_lr'] == 0
        assert config['adam_lr'] == base_rate/2 and native['adam_lr_scale'] == .5
        ids[key] = [rec['endpoint']['sha256'], rec['endpoint']['metadata_sha256']]
    for key, path in paths.items():
        assert ids[key] == [c.sha(Path(path+suffix)) for suffix in ('', '.json')]
        assert c.load(Path(path+'.json'))['weights_sha256'] == ids[key][0]

    # These controls inherit the frozen metadata template used for KC15's blend.
    template = Path(previous['paths']['blend']+'.json')
    assert c.sha(template) == previous['models']['blend'][1]
    for key, arm in [('blend', 'mixed'), ('stdblend', 'standard')]:
        a, b = [np.fromfile(paths[k], dtype='<f4') for k in ('founder', arm)]
        assert a.shape == b.shape and a.size > 0
        mid = np.add(a, b)*np.float32(.5)
        path = CONTROL/(key+'.bin')
        assert np.isfinite(mid).all() and path.read_bytes() == mid.tobytes()
        meta = c.load(template)
        meta['weights_sha256'] = c.sha(path)
        meta['config'].update(study=seal, algorithm=f'KC16 founder and {arm}')
        sidecar = path.with_suffix('.bin.json')
        assert c.canonical(meta) == c.canonical(c.load(sidecar))
        paths[key], ids[key] = str(path), [c.sha(path), c.sha(sidecar)]
    assert len({w for w, m in ids.values()}) == 13
    return paths, ids


def validate_plan(plan, pin, seal):
    if not __debug__:
        raise RuntimeError('KC16 requires assertions')
    assert sha256(c.canonical(plan)).hexdigest() == pin
    assert plan['study'] == 'KC16' and plan['kc'] == TRAIN and plan['ks'] == seal
    prior = c.ROOT/'kc15'
    previous = c.load(prior/'plan.json')
    assert sha256(c.canonical(previous)).hexdigest() == plan['kc15'] == PRIOR
    assert c.sha(prior/'receipt.json') == RECEIPT and c.sha(prior/'score.json') == SCORE
    assert set(plan) == (set(previous)-{'kc13'}) | {'kc15'}
    assert plan['numpy'] == np.__version__ and plan['torch'] == previous['torch']
    assert plan['env'] == dict(previous['env'], BOPL_RL_LOG_DIR=str(ROOT/'logs'))
    assert previous['inputs'] == plan['inputs']
    assert actors(previous, seal, plan['files']) == (plan['paths'], plan['models'])
    for group in ('files', 'inputs'):
        assert all(c.sha(c.HERE.parents[2]/k) == v for k, v in plan[group].items())
    assert plan['pilots'] == [[name, 'founder', BASE+500000+i*1000] for i, name in enumerate(ACTORS+RIVALS)]
    assert len(plan['tasks']) == COUNT and sha256(c.canonical(plan['tasks'])).hexdigest() == SCHEDULE
    for fx, entry in zip(fixtures(), plan['tasks'], strict=True):
        assert c.canonical(task(*fx)) == c.canonical(entry), fx[0]


def verify(seal, pin, receipt_sha):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('CPU only with assertions enabled')
    assert c.sha(ROOT/'receipt.json') == receipt_sha and (ROOT/'score.json').is_file()
    plan, receipt = c.load(ROOT/'plan.json'), c.load(ROOT/'receipt.json')
    validate_plan(plan, pin, seal)
    assert receipt['pin'] == pin and set(receipt) == {'pin', 'parity', 'games'}
    check_parity(plan, receipt)
    from check_kc16_score import reconstruct
    result = reconstruct(batches(ROOT, plan, receipt))
    compare(c.load(ROOT/'score.json'), result)
    assert c.sha(ROOT/'receipt.json') == receipt_sha and sha256(c.canonical(c.load(ROOT/'plan.json'))).hexdigest() == pin
    return dict(pin=pin, receipt=receipt_sha, **{k:v for k,v in result.items() if k != 'groups'})


if __name__ == '__main__':
    print(json.dumps(verify(*sys.argv[1:]), indent=2, allow_nan=False))
