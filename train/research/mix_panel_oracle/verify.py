"""Offline FM01 panel oracle. Require externally recorded seals; never dispatch or write."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys

from assignment import (CANARIES, HISTORICAL, JOBS, PATHS, PROBES, STEPS,
                        batches, canonical, check, fingerprint, sha)
from scoring import decode, summarize

ROOT = Path(__file__).resolve().parents[3]
GATE = 'strided-fp32-exact-v1'
BR = dict(training='4aaac81fea8735c45cddc4225aa5a4e1f1f00272a10dddb3d0bcba6218fc5bee',
          panel='d9d1b2126cf5cd27312e05b4fedee9cdd0defa75a7a6993ec28808d3e08c9864',
          closure='2278608c3112ef4d9105fa8120e5529b06892ac3dd993947c4aea74c5fd1a163',
          summary='c0f63b7d5f82e2f0abcc4350588977f066b0fda857bf301f268ad7e380959107')


def runtime():
    check(__debug__ and sys.dont_write_bytecode and os.sched_getaffinity(0) == {6}
          and os.getpriority(os.PRIO_PROCESS, 0) == 19 and os.getenv('CUDA_VISIBLE_DEVICES') == ''
          and os.getenv('NVIDIA_TF32_OVERRIDE') == '0' and not any(k.startswith('BOPL') for k in os.environ)
          and all(os.getenv(k) == '1' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                  'NUMEXPR_NUM_THREADS', 'RAYON_NUM_THREADS', 'PYTHONNOUSERSITE')), 'use CPU6 command in README')


def guard(root):
    rl = root/'native/artifacts/rl'
    dirs = [root, root/'train', root/'train/research', rl]
    dirs += [root/'train/research'/d for d in ('mix_run','mix_panel','mix_oracle','mix_panel_oracle')]
    dirs += [rl/d for d in '''fm01 fm01-canary fm01/panel br01 br01-canary br01/panel br01-screen dc01
        dc01/panel dc01-canary bridge01 bridge02 response01 teacher_screen01 horizon01 defense01 mirror01
        mirror01-canary bank-route-01 single01 defense01/gate horizon01/panel mirror01/panel'''.split()]
    for d in dirs:
        check(not os.path.lexists(d/'PAUSE'), 'PAUSE: '+str(d))


def seal(x):
    check(type(x) is str and re.fullmatch('[0-9a-f]{64}', x), 'invalid seal')
    return x


def parse(raw):
    def unique(items):
        d = dict(items)
        check(len(d) == len(items), 'duplicate key')
        return d

    def finite(x):
        v = float(x)
        check(math.isfinite(v), 'nonfinite value')
        return v

    obj = json.loads(raw.decode('utf-8'), object_pairs_hook=unique, parse_float=finite, parse_constant=finite)
    check(type(obj) is dict, 'expected object')
    return obj


def match(obj, **fields):
    check(canonical({k:obj[k] for k in fields}) == canonical(fields), 'field mismatch: '+','.join(fields))


class Evidence:
    def __init__(self):
        self.seals = {}

    def read(self, path, pin):
        seal(pin)
        check(path.resolve() == path and path.is_file(), 'missing or linked: '+str(path))
        raw = path.read_bytes()
        check(sha(raw) == pin == self.seals.setdefault(path,pin), 'digest mismatch: '+str(path))
        return raw

    def document(self, path, pin):
        raw = self.read(path, pin)
        obj = parse(raw)
        check(raw == canonical(obj), 'noncanonical: '+str(path))
        return obj

    def recheck(self):
        for path, pin in self.seals.items():
            self.read(path, pin)


def historical(rl, evidence):
    # Authenticate existing participants transitively. Do not re-score BR01.
    base = rl/'br01/panel'
    evidence.read(rl/'br01/complete.json', BR['closure'])
    summary = evidence.document(base/'summary.json', BR['summary'])
    check(summary['pin'] == BR['panel'] and summary['decision']['review_mix'] is True, 'BR01 gate')
    receipt = evidence.document(base/'receipt.json', summary['receipt_sha256'])
    plan = evidence.document(base/'plan.json', receipt['allocation'])
    check(sha(canonical(plan['spec'])) == plan['pin'] == BR['panel'], 'BR01 spec')
    return dict(**BR, models={k:plan['models'][k] for k in HISTORICAL},
                allocation=receipt['allocation'], receipt=summary['receipt_sha256'])


def participants(rl, evidence, spec, canary, training):
    previous = historical(rl, evidence)
    roster = previous['models'].copy()
    excluded = set()
    for short, jobs, pin in ((True,CANARIES,canary), (False,JOBS,training)):
        folder = rl/('fm01-canary' if short else 'fm01')
        closed = evidence.document(folder/'complete.json', pin)
        plan = evidence.document(folder/'plan.json', closed['allocation'])
        fit = plan['spec']
        check(set(plan) == {'pin','spec','upstream'} and plan['pin'] == spec['trainer'] == sha(canonical(fit))
              and fit['protocol'] == 'FM01' and fit['upstream'] == BR and
              fit['panel_design'] == sha(canonical(dict(spec,trainer='0'*64))), 'training/panel binding')
        check(plan['upstream'] == (previous if short else dict(previous,canary=canary)), 'upstream proof')
        records = closed['records']
        check(set(closed) == {'allocation','records'} and set(records) == {f'{a.lower()}_{s}' for a,s in jobs},
              'training inventory')
        for (arm,s), job in zip(jobs, fit['canary' if short else 'trials'], strict=True):
            key = f'{arm.lower()}_{s}'
            steps = STEPS[arm]//100 if short else STEPS[arm]
            endpoint = str(folder/key/'train/checkpoints'/f'policy-{steps:09d}.bin')
            identity = dict(arm=arm, seed=s, updates=100 if short else 10000)
            match(job, name=key, endpoint=endpoint, **identity)
            record = evidence.document(folder/key/'receipt.json', records[key])
            match(record, path=endpoint, contract_sha256=sha(canonical(job)), **identity)
            pair = [seal(record['endpoint'][k]) for k in ('sha256','metadata_sha256')]
            if short:
                excluded.add(pair[0])
            else:
                roster[arm.lower()+str(s)] = pair
    check(len(excluded) == 2 and excluded.isdisjoint(p[0] for p in roster.values()), 'canary reuse')
    return roster


def validate(root, plan, models, evidence):
    check(set(models) == set(PATHS) and canonical(plan['models']) == canonical(models) and
          len({pair[0] for pair in models.values()}) == 21, 'actor roster or duplicate weights')
    for key, pair in models.items():
        check(type(pair) is list and len(pair) == 2, 'actor pair')
        path = root/PATHS[key]
        evidence.read(path, pair[0])
        meta = parse(evidence.read(Path(str(path)+'.json'), pair[1]))
        match(meta, weights_sha256=pair[0])
    expected = {}
    for a,b,seed in PROBES:
        key = a+'/'+b
        n = plan['parity'][key]['steps_per_seat']
        check(type(n) is int and 2 <= n <= 64, 'parity steps')
        expected[key] = dict(gate=GATE, seed=seed, device='cuda', a=models[a], b=models[b],
                             steps_per_seat=n, rows=496*n, max_abs=0.0)
    check(canonical(expected) == canonical(plan['parity']), 'parity receipt')


def inventory(folder, names):
    entries = {p.name for p in folder.iterdir()}
    if 'logs' in entries:
        logs = folder/'logs'
        check(logs.is_dir() and not logs.is_symlink(), 'bad logs directory')
        entries.remove('logs')
    check(entries == {'plan.json','receipt.json','summary.json'} | {x+'.jsonl' for x in names},
          'incomplete, extra or partial files')


def rebuild(root, folder, evidence, blocks):
    schedule = list(batches())
    names = {x[0] for x in schedule}
    check(type(blocks) is dict and names == blocks.keys() and len(names) == len(schedule) == 480, 'batch inventory')
    inventory(folder, names)
    cells, stream = {}, sha256()
    for name, arm, label, kw, tasks in schedule:
        guard(root)
        raw = evidence.read(folder/(name+'.jsonl'), blocks[name]['sha256'])
        try:
            seats, proof = decode(root, raw, label, kw, tasks, stream, parse)
            check(canonical(proof) == canonical(blocks[name]), 'block receipt')
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError(f'{name}: {exc}') from exc
        for side, values in enumerate(seats):
            cells[label['seed'],arm,label['block'],label['rival'],side] = values
    return summarize(cells, stream)


def verify(root, *, pin, trainer, canary, training, receipt, summary):
    for h in (pin,trainer,canary,training,receipt,summary):
        seal(h)
    guard(root)
    rl, ev = root/'native/artifacts/rl', Evidence()
    folder = rl/'fm01/panel'
    # Never open any games until the final summary and both closures are sealed.
    closed = ev.document(folder/'summary.json', summary)
    match(closed, pin=pin, canary=canary, training=training, receipt_sha256=receipt, protocol='FM01')
    proof = ev.document(folder/'receipt.json', receipt)
    check(proof.keys() == {'allocation','blocks'}, 'receipt schema')
    plan = ev.document(folder/'plan.json', proof['allocation'])
    spec = plan['spec']
    check(plan.keys() == {'spec','pin','models','parity'} and pin == plan['pin'] == sha(canonical(spec)), 'panel pin')
    match(spec, protocol='FM01', gate=GATE, trainer=trainer, upstream=BR, panel=fingerprint())
    match(spec['environment'], BOPL_RL_FORM_BODY='1', BOPL_RL_ABILITY_SPAWNS='0', BOPL_RL_BACKEND='rust',
          BOPL_RL_LOG_DIR=str(folder/'logs'))
    models = participants(rl, ev, spec, canary, training)
    validate(root, plan, models, ev)
    rebuilt = dict(rebuild(root, folder, ev, proof['blocks']), pin=pin, canary=canary,
                   training=training, receipt_sha256=receipt)
    check(canonical(rebuilt) == canonical(closed), 'summary reconstruction failed')
    ev.recheck()
    inventory(folder, proof['blocks'])
    guard(root)
    return rebuilt


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ('pin','trainer','canary','training','receipt','summary'):
        parser.add_argument('--'+name+('' if name in ('pin','trainer') else '-sha256'), dest=name, required=True)
    args = parser.parse_args()
    runtime()
    sys.stdout.buffer.write(canonical(verify(ROOT, **vars(args))))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        sys.exit('FM01 panel refused: '+str(exc))
