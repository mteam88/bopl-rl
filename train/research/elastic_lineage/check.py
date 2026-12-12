"""Check historical snapshot consistency, not execution provenance. No network or model loads."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCAL = HERE.parents[2] / 'native/artifacts/rl'
COPIES = {
    's4': 'v5_h512_s4_clean/anneal_3b/checkpoints/policy-4000055296-ema.bin',
    '70b': 'v5_h512_70b_elastic/v5_h512_70b_ema.bin',
    '142b': 'v5_h512_142b/v5-142b-ema.bin',
}
# Learner steps, completed rounds, ranks reporting done. No original coordinator
# summary for the interrupted first body. 'restart' is LIVE, not the evaluated EMA.
PHASES = {
    'cal': (11_997_806_592, 1907, 4),
    '70b': (4_001_366_016, 636, 4),
    'restart': (16_005_464_064, None, None),
    'body': (39_988_494_336, 1589, 8),
    'zero': (0, 0, 0),
    '142b': (16_005_464_064, 636, 8),
}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def check(volume, local=LOCAL):
    manifest = json.loads((HERE/'files.json').read_bytes())
    meta, paths, digests, sizes = {}, {}, {}, {}
    for key, spec in manifest.items():
        path = Path(spec['path'])
        require(not path.is_absolute() and '..' not in path.parts, key+' path')
        data = (volume/path).read_bytes()
        paths[key] = '/vol/'+str(path)
        digests[key] = sha256(data).hexdigest()
        sizes[key] = len(data)
        require(digests[key] == spec['sha256'], key+' digest')
        if path.suffix == '.json':
            meta[key] = json.loads(data)
    require(len(set(paths.values())) == len(paths) == 21, 'manifest size')
    for key, name in COPIES.items():
        for ext, suffix in (('', ''), ('.json', '.meta')):
            require(sha256((local/(name+ext)).read_bytes()).hexdigest() == digests[key+suffix],
                    key+suffix+' local copy')
    template = meta['s4.meta']
    require(template['weights_sha256'] == digests['s4'] and template['learner_steps'] == 3_000_041_472
            and template['config']['weights'] == 'ema', 'S4 template')
    require(digests['zero'] == digests['body'], 'zero-step branch')
    extras = {'vs_v5_54b_s4_ema', 'vs_w4_missile_curve'}
    for key, (steps, rounds, ranks) in PHASES.items():
        if key != 'zero':
            expected = dict(template, config=dict(template['config'], weights='live' if key == 'restart' else 'ema'),
                            learner_steps=steps, game_steps=round(steps*4/3), weights_bytes=sizes[key],
                            weights_sha256=digests[key], sha256=digests[key])
            require(meta[key+'.meta'] == expected, key+' inherited template')
        if key == 'restart':
            e = meta['restart.eval']
            require(e['ckpt_path'] == paths[key].removesuffix('.bin')+'-ema.bin'
                    and e['global_steps'] == steps and e['tag'] == 'r00636-016005464064'
                    and set(e['extras']) == extras | {'vs_policy-final-ema'}, 'restart sibling')
            continue
        c = meta[key+'.coord']
        require((c['global_steps'], c['rounds_completed'], c['done_ranks']) == (steps, rounds, ranks)
                and c['final_ema'] == paths[key], key+' coordinator')
        probes = extras.copy()
        if key != 'cal':
            probes.add('vs_policy-r00636-016005464064' if key == 'body' else 'vs_policy-final-ema')
        for field, ptr in [('checkpoints','ema_path'), ('evals','ckpt_path')]:
            finals = [x for x in c[field] if x['tag'] == 'final']
            require(len(finals) == (2 if key == 'cal' else 1) and finals[-1] == c[field][-1], key+' finals')
            for x in finals:
                require(x[ptr] == paths[key] and x['global_steps'] == steps, key+' final pointer')
                if field == 'checkpoints':
                    require(x['rounds_completed'] == rounds, key+' rounds')
                else:
                    require(set(x['extras']) == probes, key+' eval extras')
        if key == 'cal':
            require(finals[0] == meta['cal.eval'] != finals[1], 'ambiguous cal final')
        if key == '142b':
            require(finals[0] == meta['142b.eval'], 'final eval')
    launch = json.loads((local/'modal_elastic_elastic_cal_16b_tf32_anneal.json').read_bytes())
    require(launch['anneal']['coord'] == meta['70b.coord'] and launch['init_ckpt'] == paths['cal'],
            '70b launch')
    for rel, name in [('body/coord_summary.json','body.coord'), ('anneal/coord_summary.json','zero.coord'),
                      ('anneal2/coord_summary.json','142b.coord'), ('anneal2/evals/final/eval_summary.json','142b.eval')]:
        require(json.loads((local/'investigate_142b'/rel).read_bytes()) == meta[name], name+' local summary')
    return dict(snapshot_files=len(paths), local_weight_and_sidecar_matches=list(COPIES),
                parent_sha256=digests['142b'], zero_step_duplicate=True, cal_final_evaluations=2,
                execution_verified=False, human_exposure_verified=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('volume', type=Path, help='offline mirror of the volume root')
    try:
        print(json.dumps(check(parser.parse_args().volume), indent=2))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as e:
        parser.error(str(e))
