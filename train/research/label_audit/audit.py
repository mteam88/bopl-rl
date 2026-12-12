"""X01 development labels only; run only after successful full X01 verification."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'rank_transfer'))
import fit

PIN = 'ceb55aff808480dbc7bedcd06d82fcc61d363f65ad93156092a4ce62c1f04239'
CONTRASTS = ('vs_raw', 'vs_uniform', 'vs_prior')


def support(menu, kit, ready):
    """Actor-visible cooldown proxy, not simulated execution."""
    if not (ready[..., 1] <= ready[..., 0]).all():
        raise ValueError('strict cooldown flag without weak flag')
    masks = menu[:, :, 1].astype(int) >> 1
    requested = (masks[:, :, None] & np.array([1, 2, 4])) != 0
    available = requested & ((kit != 0) & (ready[..., 1] == 1))[:, None, :]
    first = np.take_along_axis(kit, available.argmax(axis=2), axis=1)
    target = np.where(available.any(axis=2), first, 0)
    single = (requested.sum(axis=2) == 1) & (target != 0)
    single[:, 0] = False
    different = single & (target != target[:, :1])
    return dict(changed_mask=masks != masks[:, :1], ready_single=single,
                from_none=different & (target[:, :1] == 0),
                switch_id=different & (target[:, :1] != 0))


def sensitivity(effects):
    """Enumerate whole-map sign flips. Symmetry assumption; not randomization."""
    if len(effects) != 8:
        raise ValueError('expected eight validation maps')
    # The flipped mean is at least the observed iff the flipped subset sums to <= 0.
    subset = (np.arange(256)[:, None] >> np.arange(8)) & 1
    tail = float(((subset * effects).sum(axis=1) <= 0).mean())
    leave = (effects.sum() - effects) / 7
    return dict(by_map=effects.tolist(), positive=int((effects > 0).sum()),
                leave_one_out=[float(leave.min()), float(leave.max())],
                sign_flip_tail=tail, bonferroni6=min(1., 6*tail))


def analyze(data, receipts, model, *, validation):
    """Receipts in X01 order. Direction j always *scores* on stream j."""
    inputs, levels, adv = fit._split(data)
    _, kit, menu = inputs
    counts = np.array([len(r['selected']) for r in receipts])
    eligible = np.array([len(r['eligible']) for r in receipts])
    decisions = np.array([r['decisions'] for r in receipts])
    maps = [r['level'] for r in receipts[::4]]
    game = np.repeat(np.arange(len(receipts)), counts)
    if (len(set(maps)) != len(maps) or [r['level'] for r in receipts] != np.repeat(maps, 4).tolist()
            or not np.array_equal(counts, np.minimum(eligible, 128))
            or not np.array_equal(levels, np.repeat(maps, 4)[game])):
        raise ValueError('invalid map groups or reservoir sizes')
    logp = fit._array(data['logp'], menu.shape, 'logp')
    ready = fit._array(data['ready'], kit.shape + (2,), 'ready', 2)
    proxy = support(menu, kit, ready)
    switch = proxy['switch_id'].any(axis=1)[:, None]
    raw_max = adv.argmax(axis=2)
    teacher = raw_max[:, ::-1]
    ridge = fit._indices(inputs, np.asarray(model['w']), model['bias'])
    prior = logp[:, 1:].sum(axis=2).argmax(axis=1) + 1
    uniform = adv[:, :, 1:].mean(axis=2)
    index = np.arange(len(game))[:, None]
    streams = np.arange(2)

    def per_game(x):
        sums = np.zeros((len(receipts), 2))
        np.add.at(sums, game, x)
        return sums / np.maximum(1, counts[:, None])

    def effects(x):
        paired = per_game(x) * (eligible/decisions)[:, None]
        return paired.reshape(-1, 4, 2).mean(axis=1)

    def summarize(idx):
        override = idx != 0
        chosen = adv[index, streams, idx]
        matched = override * uniform
        random_timing = per_game(override)[game] * uniform
        gain = chosen - matched
        values = dict(vs_raw=chosen, vs_uniform=gain,
                      vs_prior=chosen - override * adv[index, streams, prior[:, None]],
                      uniform_random_timing=random_timing, timing=matched-random_timing,
                      on_switch_menu=switch*gain, off_switch_menu=(~switch)*gain,
                      override_per_decision=override)
        metrics = {}
        for key, x in values.items():
            pair = effects(x)
            by_map = pair.mean(axis=1)
            metrics[key] = dict(mean=float(by_map.mean()), by_scoring_stream=pair.mean(axis=0).tolist())
            if validation and key in CONTRASTS:
                metrics[key].update(sensitivity(by_map))
        counts_by_stream = {'override': override, **{k: v[index, idx] for k,v in proxy.items()}}
        return dict(metrics=metrics, choices_by_scoring_stream={
            k:v.sum(axis=0).tolist() for k,v in counts_by_stream.items()})

    return dict(maps=maps, games=len(receipts), no_trigger_games=int((eligible == 0).sum()),
                decisions=int(decisions.sum()), eligible=int(eligible.sum()), retained=len(game),
                menus={k:int(v.any(axis=1).sum()) for k,v in proxy.items()},
                flat_by_stream=(np.ptp(adv, axis=2) == 0).sum(axis=0).tolist(),
                top_disagreements=int((teacher[:, 0] != teacher[:, 1]).sum()),
                same_stream_max=float(effects(adv.max(axis=2)).mean()),
                optimism=float(effects(adv.max(axis=2) - adv[index, streams, teacher]).mean()),
                T=summarize(teacher), S=summarize(np.repeat(ridge[:, None], 2, axis=1)))


def audit(path):
    if not __debug__:
        raise RuntimeError('X01 verification requires assertions')
    done = json.loads((path/'done.json').read_bytes())  # deliberately first
    import verify
    import xpanel as x
    if not 0 < done['cpu_seconds'] < x.CAP or x.digest(path/'freeze.json') != done['freeze']:
        raise ValueError('invalid X01 completion')
    files = json.loads((path/'freeze.json').read_bytes())['files']
    dev_files = ('inputs.json', 'development.json', 'train.npz', 'valid.npz', 'model.json', 'diagnostics.json')
    if any(x.digest(path/k) != files[k] for k in dev_files):
        raise ValueError('development digest mismatch')
    data = json.loads((path/'inputs.json').read_bytes())
    if x.pin(data) != PIN:
        raise ValueError('unexpected X01 input pin')
    for module in (x, verify, fit):
        source = Path(module.__file__).resolve()
        if x.digest(source) != data['inputs']['sha256'][str(source.relative_to(x.ROOT))]:
            raise ValueError('X01 verification source changed')
    model, _ = verify.validate_dev(path, data['dev'])
    receipts = json.loads((path/'development.json').read_bytes())
    result = dict(pin=PIN, freeze=done['freeze'], unit='paired shadow return per raw decision; not match score')
    for name, games in [('train', receipts[:96]), ('valid', receipts[96:])]:
        with np.load(path/f'{name}.npz', allow_pickle=False) as z:
            result[name] = analyze(dict(z), games, model, validation=name == 'valid')
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('path', type=Path)
    args = ap.parse_args()
    if os.nice(0) < 15 or os.getenv('CUDA_VISIBLE_DEVICES') != '' or any(
            os.getenv(k + '_NUM_THREADS') != '1' for k in ('OPENBLAS', 'OMP', 'MKL')):
        ap.error('use nice -n15, hidden CUDA and single-threaded BLAS as documented')
    print(json.dumps(audit(args.path), indent=2, allow_nan=False))
