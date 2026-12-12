"""CPU-only endpoint audit. No imports of the trainer, simulation or native binding."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
A = ROOT / 'native/artifacts/rl'
PARENT = A / 'v5_h512_142b/v5-142b-ema.bin'
RUNS = [(d, s) for d in (0, 9) for s in (12201, 12202)]
CHECKPOINTS = [f'checkpoints/policy-{i:09d}.bin' for i in (0, 16_384_000)]
FILES = ['config.json', 'metrics.jsonl', 'result.json'] + [
    name + suffix for name in CHECKPOINTS for suffix in ('', '.json')]
# Pins every byte of the inputs below, including sidecars and the layout reader.
PIN = 'f0b3ccb50e66059b7703f4abc24f85b9f450613e65db837c44b1852e680b8111'


def require(ok, context):
    if not ok:
        raise ValueError(context)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def identity(paths):
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    require(digest == PIN, f'input manifest changed: {digest}')
    return hashes


def summary(folder, delay, seed, parent):
    cfg = read(folder / 'config.json')
    ini, end = [folder / name for name in CHECKPOINTS]
    require(ini.read_bytes() == PARENT.read_bytes(), 'initial bytes differ')
    require(cfg['init_weights'] == dict(sha256=sha(PARENT), metadata_sha256=sha(Path(str(PARENT)+'.json'))), 'bootstrap')
    require(cfg['evaluation_baseline_identity'] == dict(sha256=sha(ini), metadata_sha256=sha(Path(str(ini)+'.json'))), 'reference')
    for file, steps, learner in [(ini, 0, 0), (end, 16_384_000, 12_288_000)]:
        side = read(Path(str(file)+'.json'))
        for k in ('architecture', 'precision', 'obs_size', 'hidden', 'num_layers', 'aim_fourier', 'aim_ar', 'v4_shape', 'action_sizes'):
            require(side[k] == parent[k], f'{folder}: {k}')
        require((side['weights_sha256'], side['step'], side['learner_steps']) == (sha(file), steps, learner), 'sidecar')
        want = cfg if steps else dict(cfg, evaluation_baseline=None, evaluation_baseline_identity=None)
        require(side['config'] == want, 'config mismatch')
    receipt = read(folder/'result.json')
    require(receipt['status'] == 'complete' and receipt['step'] == receipt['target_steps'] == 16_384_000 and
            receipt['learner_steps'] == receipt['target_learner_steps'] == 12_288_000, 'partial run')
    env, train = cfg['native']['env'], cfg['native']['train']
    require(cfg['seed'] == env['seed'] == train['seed'] == seed and
            cfg['learner_delay_ticks'] == env['learner_delay'] == delay, 'assignment')
    require(cfg['optimizer'] == 'muon-adamw' and train['minibatch_size'] == 12288 and
            cfg['learner_passes'] == 1 and cfg['workers'] == 128 and train['horizon'] == 128, 'geometry')
    rows = [json.loads(s) for s in (folder/'metrics.jsonl').read_bytes().splitlines()]
    require([r['update'] for r in rows] == [1, *range(10, 501, 10)] and
            all(r['learner_steps'] == r['update']*24576 for r in rows), 'metrics schedule')
    keys = ('kl', 'clip_fraction', 'gradient_norm', 'entropy_aim', 'entropy_buttons', 'entropy_hold')
    stats = dict(logged_updates=len(rows), mean={k:float(np.mean([r[k] for r in rows])) for k in keys},
                 logged_norm_over_limit=sum(r['gradient_norm'] > train['max_grad_norm'] for r in rows))
    del cfg['evaluation_baseline'], cfg['evaluation_baseline_identity'], cfg['learner_delay_ticks'], env['learner_delay']
    return cfg, stats, np.fromfile(end, '<f4')


def compare(w, x):
    # Flatten row subsets before inner products. Use float64 even for subtraction.
    n = np.linalg.norm(x, axis=1)
    require((n > 0).all() and np.linalg.norm(w) > 0, 'undefined alignment')
    def cos(i, j):
        return round(float((x[i] @ x[j]) / (n[i]*n[j])), 8)
    return dict(move_pct=(100*n/np.linalg.norm(w)).round(8).tolist(),
                cosine_between_seeds=[cos(0, 1), cos(2, 3)], cosine_between_delays=[cos(0, 2), cos(1, 3)],
                changed_weights=np.count_nonzero(x, axis=1).tolist(), size=w.size)


def main():
    folders = [A/'zero_ab'/f'base{d}_{s}' for d, s in RUNS]
    paths = [ROOT/'eval/layout.py', PARENT, Path(str(PARENT)+'.json')] + [p/f for p in folders for f in FILES]
    hashes = identity(paths)
    sys.path.insert(0, str(ROOT/'eval'))
    import layout
    parent = read(Path(str(PARENT)+'.json'))
    require(parent['weights_sha256'] == sha(PARENT) and parent['precision'] == 'float32' and
            parent['v4_shape']['belief_aux'] == 1 and parent['v4_shape']['critic_detach'] == 0, 'parent')
    w = np.fromfile(PARENT, '<f4').astype(np.float64)
    metric, pairs, ends = {}, {}, []
    for (delay, seed), folder in zip(RUNS, folders):
        cfg, metric[folder.name], endpoint = summary(folder, delay, seed, parent)
        require(pairs.setdefault(seed, cfg) == cfg, 'unexpected paired config change')
        ends.append(endpoint)
    binding, = {c['native_binding_sha256'] for c in pairs.values()}
    x = np.stack(ends) - w
    require(np.isfinite(x).all(), 'nonfinite weights')
    tensors = layout.policy_v4_tensors(parent['hidden'], parent['num_layers'], parent['aim_fourier'],
                                       parent['aim_ar'], **parent['v4_shape'])
    stats, offset = {}, 0
    for name, (h, width) in tensors:
        def rows(label, lo, hi):
            sl = slice(offset + lo*width, offset + hi*width)
            stats[label] = compare(w[sl], x[:, sl])
        rows(name, 0, h)
        if name == 'actor':
            require(h == 165, 'decoder order')
            rows('actor.aim', 0, 144)
            rows('actor.buttons', 144, 160)
            rows('actor.hold', 160, 165)
        if name == 'belief_b2':
            require(h == 48, 'privileged target width')
            energy = (x[:, offset:offset+h*width].reshape(4, h, width)**2).sum(axis=2)
            stats[name]['offset_43_44_fraction'] = (energy[:, 43:45].sum(axis=1)/energy.sum(axis=1)).round(8).tolist()
        offset += layout.aligned(h*width)
    require(offset == w.size, 'incomplete decoder')
    return dict(order=[p.name for p in folders], files=hashes, logged_metrics=metric, tensors=stats,
                native_binding_sha256=binding, manifest_sha256=PIN)


if __name__ == '__main__':
    print(json.dumps(main(), indent=2, sort_keys=True, allow_nan=False))
