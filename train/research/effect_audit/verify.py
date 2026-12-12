"""Check E01 saved predictions, independently reconstruct the primary contrasts."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'effect_fit'))
import run

PIN = '0d42390248aaa0409b29848d532f2830bc6898b5df6991adc3cc3c4ed1ae504a'


def main():
    if not __debug__:
        raise RuntimeError('enable assertions')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = run.OUT
    receipt = json.loads((src/'done.json').read_bytes())
    manifest = json.loads((src/'inputs.json').read_bytes())
    assert run.lock() == manifest and 0 < receipt['cpu'] < 1200
    assert sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() == receipt['pin'] == PIN
    meta, x, train, data, lp, counts = run.admit()
    assert meta == receipt['source'] and len(train) == receipt['ntrain'] == 12237
    assert len(lp) == 3944 and len(data) == len(counts) == 124
    pred = {}
    with torch.no_grad():
        for arm in run.scorer.ARMS:
            keys = []
            for seed in run.scorer.SEEDS:
                key = f'{arm}_{seed}'
                path = src/(key+'.pt')
                assert run.report.rc.digest(path) == receipt['weights'][key]
                model = run.scorer.Scorer(x, arm!='Y')
                model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
                model.eval()
                q = torch.cat([model({k:v[i:i+128] for k,v in x.items()})[...,0]
                               for i in range(len(train), len(x['y']), 128)]).numpy().astype(float)
                assert sha256(q.tobytes()).hexdigest() == receipt['predictions'][key]
                keys.append(key)
                pred[key] = q
            pred[arm] = np.mean([pred[key] for key in keys], axis=0)
    truth = np.vstack([a[:, :, -1, :, 0].mean(1) for _,_,a in data])
    result = receipt['result']
    assert run.measure.evaluate(truth, lp, pred, counts) == result
    # No production reduction, grouping or decision helpers for this cross-check.
    out = []
    pos = 0
    for idx, _, a in data:
        game = np.zeros(3)
        for j in range(len(idx)):
            k = int(np.argmax(pred['Effects'][pos]))
            prior = int(np.argmax(lp[pos]))
            for row in a[j, :, 2, :, 0]:
                ref = [row[0], sum(row[1:])/3 if k else row[0], row[prior]]
                game += (row[k]-np.array(ref))/(2*len(idx))
            pos += 1
        out.append(game)
    maps = np.array(out).reshape(31,4,3).mean(axis=1)
    rng = np.random.Generator(np.random.PCG64(81675999))
    boot = rng.choice(maps, size=(30000,31), axis=0).mean(axis=1)
    gate = True
    for j, key in enumerate(('vs_raw','vs_uniform','vs_prior')):
        stats = result['Effects'][key]
        bounds = np.percentile(boot[:,j], [100/120, 100-100/120])
        np.testing.assert_allclose([maps[:,j].mean(), *bounds], [stats['mean'], *stats['simultaneous']], atol=1e-12, rtol=0)
        gate &= bool(bounds[0] > 0)
    gate &= all(np.array(out).reshape(31,2,2,3)[...,0].mean(axis=(0,2)) > 0)
    assert gate == result['advance']
    print('E01 verified:', pos, 'validation roots; nine saved fits; advance:', gate)


if __name__ == '__main__':
    main()
