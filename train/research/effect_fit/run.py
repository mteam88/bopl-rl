"""E01: admit closed E00, learn on the fixed train split, then open validation once."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import scorer
import measure
import features

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'fork_effect'))
import report

SOURCE = '42cf8639a0a199d3cb6bce16ceadc5e68fde2d5539dca3ad317401cbc075d359'
OUT = report.rc.ROOT/'effect_fit01'
CUT = 93*4
CAP = 1200


def lock():
    files = [p for p in HERE.iterdir() if p.suffix in {'.md', '.py', '.sh'}]
    files.append(report.f.HERE/'report.py')
    return dict(files={str(p.relative_to(HERE.parent)):report.rc.digest(p) for p in files},
                source=report.rc.digest(report.OUT/'done.json'), e00=report.PIN,
                torch=torch.__version__, numpy=np.__version__, python=sys.version,
                cap=CAP, seeds=list(scorer.SEEDS), arms=list(scorer.ARMS), cut=CUT)


def save(name, data):
    with (OUT/name).open('x') as fp:
        json.dump(data, fp, sort_keys=True, indent=2, allow_nan=False)
        fp.write('\n')


def admit():
    summary, games, series, replay, labels = report.check(report.PIN)
    assert summary['sha256'] == SOURCE and features.LAGS == report.f.LAGS
    np.testing.assert_array_equal(features.COLS, report.f.COLS)
    records = [(len(t), a[..., 0]) for t, (_, _, a) in zip(series, labels, strict=True)]
    gate = report.score.analyze(records)['all']['equal_game']['h6']['vs_raw']
    assert gate['ci95'][0] > 0, 'E00 gate failed'
    parts, lp = [], []
    counts = np.array([len(idx) for idx,_,_ in labels])
    for i, (g, t, (idx, lag, _)) in enumerate(zip(games, series, labels, strict=True)):
        if not len(idx):
            continue
        obs, y, _ = report.rc.read(i, g, t, replay['files'])
        r = t[idx]
        parts.append(scorer.inputs(obs[idx], lag, r['menu'], r['logp'], y[idx]))
        if i >= CUT:
            lp.append(r['logp'].astype(float).sum(-1))
    x = {k:torch.cat([p[k] for p in parts]) for k in parts[0]}
    assert all(len(t)==counts.sum() for t in x.values())
    train = scorer.targets(np.concatenate([a for _, _, a in labels[:CUT]]))
    assert int(counts[:CUT].sum()) == len(train)
    return summary, x, train, labels[CUT:], np.concatenate(lp), counts[CUT:]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='verify admission and feature packing only')
    mode.add_argument('--pin')
    args = ap.parse_args()
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') != '' or os.nice(0) < 15:
        raise RuntimeError('use run.sh; assertions, low priority and CPU only required')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest = lock()
    pin = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    assert manifest['source']==SOURCE and (args.check or args.pin == pin)
    if not args.check:
        OUT.mkdir()
        save('inputs.json', manifest)
    summary, x, train, valid, lp, counts = admit()
    assert manifest == lock()
    print('Admitted E01 pin', pin, 'train', len(train), 'validation', len(lp))
    if args.check:
        return
    pred, weights, hashes = {}, {}, {}
    for seed in scorer.SEEDS:
        for arm in scorer.ARMS:
            key = f'{arm}_{seed}'
            net, q = scorer.fit(x, train, len(train), arm, seed)
            with (OUT/(key+'.pt')).open('xb') as fp:
                torch.save(net.state_dict(), fp)
            weights[key] = report.rc.digest(OUT/(key+'.pt'))
            pred[key] = q
            hashes[key] = hashlib.sha256(q.tobytes()).hexdigest()
            print(key, 'complete, CPU s', round(time.process_time(), 2))
    for arm in scorer.ARMS:
        pred[arm] = np.mean([pred[f'{arm}_{s}'] for s in scorer.SEEDS], axis=0)
    assert manifest == lock() == json.loads((OUT/'inputs.json').read_bytes())
    # Full receipt and input recheck before joining any validation targets to scores.
    assert report.check(report.PIN)[0] == summary
    truth = np.concatenate([a[:, :, 2, :, 0].mean(1) for _, _, a in valid])
    result = measure.evaluate(truth, lp, pred, counts)
    assert manifest == lock() and time.process_time() < CAP
    save('done.json', dict(pin=pin, cpu=time.process_time(), source=summary, ntrain=len(train),
                           weights=weights, predictions=hashes, result=result))


if __name__ == '__main__':
    main()
