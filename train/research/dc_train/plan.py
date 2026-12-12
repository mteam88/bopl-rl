"""DC01 training recipe check only. Does not inspect any open study or reserve work."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from response import run as rsp
from response.run import require

FAMILY = 'close-brawl'
RESPONSE_PIN = '6ec71125479362a4cd84f1b22ac1ddb37da0f4c94dd01408a2c44cf734c4a910'
TABLE_PINS = {
    12881: '836287ea44fbea752f5761d35f39d78bacc8743c61699757649aac0b50043c83',
    13137: '11e62cbd9850eb0f04c9f3a6dc82ea607d8ab84f46b4a6fcbcb3c2d84130f6d7',
}


def pin(obj):
    return sha256(rsp.canonical(obj)).hexdigest()


def lineups(seed):
    rng = random.Random(f'DC01:{seed}')
    return [rng.choices(rsp.IDS, k=3) + row[3:] for row in rsp.lineups(FAMILY, seed)]


def check_table(seed, rows):
    original = rsp.lineups(FAMILY, seed)
    require(len(rows) == 256 and all(len(r) == 6 and all(type(a) is int and a in rsp.IDS for a in r)
                                     for r in rows), 'invalid loadout')
    require([r[3:] for r in rows] == [r[3:] for r in original], 'defender ordering')
    require(sha256(rsp.table(rows)).hexdigest() == TABLE_PINS[seed], 'broad table drift')
    require({a for r in rows for a in r[:3]} == set(rsp.IDS), 'incomplete concrete ID coverage')
    specialist = {tuple(r[:3]) for r in original}
    kits = [tuple(r[:3]) for r in rows]
    return dict(distinct=len(set(kits)), repeated_slot_rows=sum(len(set(k)) < 3 for k in kits),
                specialist_order_rows=sum(k in specialist for k in kits))


def trial(seed, base, rows):
    stats = check_table(seed, rows)
    dest = rsp.A / 'dc01' / f'broad_{seed}'
    argv = base['argv'].copy()
    for flag, name in [('--output', 'train'), ('--loadout-set', 'lineups.txt')]:
        i = argv.index(flag) + 1
        require(argv[i] == str(rsp.directory(FAMILY, seed) / name), flag + ' path drift')
        argv[i] = str(dest / name)
    parent = rsp.ROOT / rsp.pins()['models']['142b']['path']
    require(argv == rsp.command(seed, dest, parent), 'unmatched trainer arguments')
    parsed = rsp.parsed(argv, rows)
    require(parsed == {k: base[k] for k in parsed}, 'unmatched resolved training recipe')
    return dict(**parsed, argv=argv, lineups_sha256=TABLE_PINS[seed], learner_table=stats,
                final=str(dest / 'train' / rsp.FINAL))


def manifest():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and 'pufferlib._C' not in sys.modules,
            'CPU check requires CUDA_VISIBLE_DEVICES= and a clean interpreter')
    ref = rsp.manifest(FAMILY)
    require(pin(ref) == RESPONSE_PIN and tuple(TABLE_PINS) == rsp.SEEDS, 'D01 recipe pin mismatch')
    tables = {s: lineups(s) for s in rsp.SEEDS}
    trials = {str(s): trial(s, ref['trials'][str(s)], rows) for s, rows in tables.items()}
    require(len({tuple(sorted(r[3:])) for rows in tables.values() for r in rows}) == 512,
            'overlapping unordered defenders')
    require('pufferlib._C' not in sys.modules, 'CUDA binding imported')
    files = [HERE / name for name in ('plan.py', 'deals.py', 'draw.c', 'test_plan.py')]
    files += [HERE.parent / 'proposals/D0_CONTROL.md']
    return dict(protocol='DC01-training-proposal', response_pin=RESPONSE_PIN,
                sources={str(p.relative_to(rsp.ROOT)): rsp.digest(p) for p in files},
                **{k: ref[k] for k in ('parent', 'inputs', 'environment', 'python', 'numpy')},
                per_seed=dict(updates=rsp.STEPS // rsp.BATCH, learner=rsp.STEPS,
                              physical=2*rsp.STEPS, padded=3*rsp.STEPS), trials=trials)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check'])
    parser.parse_args()
    plan = manifest()
    print(json.dumps(dict(proposal_pin=pin(plan), per_seed=plan['per_seed'],
                          tables={s: dict(sha256=t['lineups_sha256'], **t['learner_table'])
                                  for s, t in plan['trials'].items()}), indent=2))
