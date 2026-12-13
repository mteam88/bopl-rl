"""FM01 panel library. Caller owns reservation, runtime guards, training proof and closure."""
import os
from pathlib import Path
import re

from br_run import panel as br
from broad_screen.run import ev
from mix_panel import fixture as f, score
from response.run import canonical, require

SCHEDULE = '1e20e3b572df4f0c171471bee75373dcb9f33bed95f0abc48115bbaa23de6d66'


def _identity(pair):
    require(type(pair) is list and len(pair) == 2 and all(
        type(x) is str and re.fullmatch('[0-9a-f]{64}', x) for x in pair), 'bad actor identity')


def _roster(models):
    require(type(models) is dict and len(models) == 21 and models.keys() == f.PATHS.keys(), 'actor roster')
    for pair in models.values():
        _identity(pair)
    require(len({weights for weights, _ in models.values()}) == 21, 'duplicate weights')


def load(key, pair, device='cuda'):
    _identity(pair)
    require(key in f.PATHS, 'unknown actor')
    path = f.PATHS[key]
    if key in br.f.PATHS:
        require(path == br.f.PATHS[key] and f.WRITERS[key] == br.f.WRITERS[key], 'BR01 routing')
        return br.load(key, pair, device)
    # Only the twelve new F/M endpoints need the h512 route under a new path.
    require(f.h.identify(path) == pair, 'changed weights: '+key)
    part = ev.layout.load(ev.gpu, path, device=device)
    actor = part['actor']
    require(part['path'] == str(path.resolve()) and part['ablate'] == actor.ablate == f.WRITERS[key] == 112
            and part['actflags'] == actor.actflags == 0 and not actor.use_bf16
            and (actor.hidden, actor.aim_ar) == (512, 1) and actor.layout_gate == ev.layout.VERSION
            and f.h.identify(path) == pair, 'routing: '+key)
    return part


def validate(models, parity):
    _roster(models)
    probes = f.pilots()
    require(type(parity) is dict and len(probes) == len(parity) == 38
            and set(parity) == {a+'/'+b for a,b,_ in probes}, 'pilot roster')
    for a,b,seed in probes:
        record = parity[a+'/'+b]
        require(type(record) is dict and type(record.get('seed')) is int, 'pilot identity')
        ev.layout.validate(record, models[a], models[b], seed)


def _check_spec(spec, pin):
    require(spec['protocol'] == 'FM01' and spec['panel']['schedule_sha256'] == SCHEDULE
            and ev.checksum(spec) == pin, 'wrong FM01 allocation')


def dispatch(folder, spec, pin, models, guard):
    """Use one already-reserved folder. Never resume, seal or score here."""
    folder = Path(folder)
    guard()
    _check_spec(spec, pin)
    _roster(models)
    require(not any(folder.iterdir()), 'nonempty reservation')
    require(f.h is ev.horizon and f.h.gpu is ev.gpu and f.dc is ev.panel and f.br is br.f
            and canonical(spec['panel']) == canonical(f.fingerprint()), 'panel drift')
    actors = {}
    for key in f.PATHS:
        guard()
        actors[key] = load(key, models[key])
    parity = {}
    for a,b,seed in f.pilots():
        guard()
        parity[a+'/'+b] = ev.layout.preflight(f.h, actors[a], actors[b], seed)
    validate(models, parity)
    plan = dict(spec=spec, pin=pin, models=models, parity=parity)
    guard()
    with (folder/'plan.json').open('xb') as out:
        out.write(canonical(plan))
    blocks = {}
    for name,_,a,b,kw in f.batches():
        guard()
        path = folder/(name+'.jsonl')
        require(name not in blocks and not os.path.lexists(path), 'duplicate batch')
        left, right = f.PATHS[a], f.PATHS[b]
        # evaluate_matchup uses open('w'). Keep its output private until an
        # atomic no-replace link succeeds; keep any failed attempt for forensics.
        tmp = path.with_suffix('.partial')
        tmp.touch(exist_ok=False)
        result = ev.gpu.evaluate_matchup(str(left), str(right), pa_loaded=actors[a], pb_loaded=actors[b],
                                         games_out=tmp, **kw)
        os.link(tmp, path)
        tmp.unlink()
        blocks[name] = ev.trial.check_batch(name, left, right, kw, result, path)
        print(len(blocks), '/', f.BATCHES, 'blocks complete', flush=True)
    require(len(blocks) == f.BATCHES == 480, 'missing batch')
    return plan, blocks


def reconstruct(folder, plan, receipt_sha256):
    """Caller independently authenticates models, pin and receipt digest before release."""
    def clean():
        require(not any(Path(folder).glob('*.partial')), 'unfinished panel attempt')

    clean()
    require(plan.keys() == {'spec', 'pin', 'models', 'parity'}, 'plan schema')
    _check_spec(plan['spec'], plan['pin'])
    validate(plan['models'], plan['parity'])
    # score() exhausts the iterator, including its final raw digest recheck.
    result = score.score(f.validated_records(folder, plan, receipt_sha256))
    clean()
    require(result['protocol'] == 'FM01' and result['games'] == f.GAMES == 119040
            and result['worlds'] == 8928, 'summary identity')
    return dict(result, pin=plan['pin'], receipt_sha256=receipt_sha256)
