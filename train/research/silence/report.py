"""Retrospective bounds from zero_ab. Reads archived receipts, no evaluator imports."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RL = ROOT / 'native/artifacts/rl'
D = RL / 'zero_ab'
PARENT = RL / 'v5_h512_142b/v5-142b-ema.bin'
EMA = 'b6b0a6a1cec4583362f06882bb050e659df44fb906c8c564279be111e09c2e1e'
SEEDS = (12201, 12202)
TRACKS = {'any3': [('base0', 'parent'), ('base0', 'base9'), ('shared0', 'base0')],
          'order': [('base0', 'base0'), ('shared0', 'shared0')]}
SD = 6960
BOOT, REPS = 81348000, 10000


def read(path, hashes):
    data = path.read_bytes()
    key = str(path.relative_to(ROOT))
    digest = hashlib.sha256(data).hexdigest()
    assert hashes.setdefault(key, digest) == digest
    return data


def models(hashes):
    weights = {}
    for name in ('parent', 'base0', 'base9', 'shared0'):
        for seed in SEEDS:
            path = PARENT if name == 'parent' else D / f'{name}_{seed}/checkpoints/policy-016384000.bin'
            data = read(path, hashes)
            meta = json.loads(read(Path(str(path)+'.json'), hashes))
            assert meta['weights_sha256'] == hashlib.sha256(data).hexdigest()
            if name == 'parent':
                assert meta['weights_sha256'] == EMA
            else:
                cfg = meta['config']
                assert meta['step'] == 16384000 and meta['learner_steps'] == 12288000
                assert cfg['learner_delay_ticks'] == int(name[-1]) and cfg['seed'] == seed
                assert cfg.get('shared_actor', False) == (name == 'shared0')
                assert cfg['init_weights'] == dict(sha256=EMA, metadata_sha256=hashes[str(PARENT.relative_to(ROOT))+'.json'])
            weights[name,seed] = str(path)
    return weights


def schedule(track, idx, maps):
    pinned = track == 'order'
    base = 5283250 + 1000*idx if pinned else 1283250 + 2000*idx
    kw = dict(pairs=500 if pinned else 1000, seed_base=base, n_threads=6 if pinned else 10,
              n_slots=512, use_bf16=False, delay_a=0, delay_b=0)
    x, y = [16,28,14], [28,14,16]
    if pinned:
        kw.update(a_kits=[x], b_kits=[y])
    rng = np.random.default_rng(base)
    order = maps.copy()
    np.random.default_rng(base ^ 0x5A5A5A5A).shuffle(order)
    pool = [i for i in range(1,39) if i not in (12,15)]
    tasks = []
    for pair in range(kw['pairs']):
        kits = x+y if pinned else rng.choice(pool, 6).tolist()
        for side in (0,1):
            seats = y+x if side and pinned else kits
            tasks.append(dict(pair=pair, seed_base=base, seed=base+pair, map=order[pair%124],
                              side=side, kits=seats, a_kit=seats[side*3:side*3+3]))
    return kw, tasks


def bounds(behavior, ticks):
    """Lower bounds in ticks: one contiguous common block, and all joint silence."""
    n = behavior['decisions']
    assert 0 < ticks <= 10800 and n == (ticks+3)//4
    longest = []
    active_max = 0
    for side in 'ab':
        s = behavior['idle_max_s_'+side]
        k = round(s*15)
        assert 0 <= k <= n and round(k/15, 2) == s
        buttons = behavior['buttons_'+side]
        assert len(buttons) == 4 and all(0 <= i <= n for i in buttons)
        assert max(buttons[1:]) <= n-k and (k == n) == (sum(buttons[1:]) == 0)
        assert behavior['free_'+side] + behavior['latched_'+side] == n
        longest.append(k)
        # Active decisions cannot outnumber slot-bit counts or lie in this seat's longest gap.
        active_max += min(n-k, sum(buttons[1:]))
    # Two intervals in n decisions overlap on at least this many successive decisions.
    # Only the last decision can be short. Keep the worst-case three-tick penalty.
    run = max(0, 4*(sum(longest)-n)-3)
    total = max(0, ticks-4*active_max)
    assert run <= total <= ticks
    return run, total


def record(r):
    ticks, b = r['ticks'], r['behavior']
    run, total = bounds(b, ticks)
    before = max(0, run-max(0,ticks-SD))
    credit = sum(r['credited'])
    assert len(r['credited']) == 2 and all(0 <= p <= c for p,c in zip(r['pre_sd_credited'],r['credited'],strict=True))
    assert b['engage_s'] is not None or b['close_frac'] == 0
    pressed = [any(b['buttons_'+s][1:]) for s in 'ab']
    return dict(map=r['map'], ticks=ticks, late=ticks >= SD, boundary=SD <= ticks <= SD+2,
                both_pressed=all(pressed), neither_pressed=not any(pressed),
                run30_both_pressed=run>=1800 and all(pressed),
                timeout=r['draw_kind']=='timeout', never_close=b['engage_s'] is None,
                credit_games=credit>0, credit_events=credit,
                run30=run>=1800, run60=run>=3600, run90=run>=5400,
                run30_pre_cutoff=before>=1800, run_ticks=run, run_ticks_pre_cutoff=before,
                total_silent_ticks=total)


def load(stem, a, b, kw, tasks, hashes):
    receipt = json.loads(read(D / (stem+'.json'), hashes))
    assert (receipt['a'],receipt['b'],receipt['kw']) == (a,b,kw), stem
    result = receipt['result']
    assert all(result.get(k, 0)==0 for k in ('delay_a','delay_b'))
    lines = read(D / (stem+'.jsonl'), hashes).splitlines()
    assert len(lines)==result['games']==2*result['pairs']==len(tasks)
    games, outcomes, idle_a = [], [], []
    for line, task in zip(lines,tasks,strict=True):
        r = json.loads(line)
        assert (r['a'],r['b'])==(a,b) and all(r[k]==v for k,v in task.items()), (stem, task)
        outcomes.append(r['outcome'])
        idle_a.append(r['behavior']['idle_max_s_a'])
        games.append(record(r))
    assert [outcomes.count(x) for x in ('a','b','draw')] == [result[k] for k in ('wins','losses','draws')]
    assert result['idle_med_s_a'] == round(float(np.median(idle_a)), 1)
    assert result['sd_rate'] == round(sum(r['late'] for r in games)/len(games),4)
    return {k:np.array([g[k] for g in games], dtype=np.int64) for k in games[0]}


def summary(data, mask=slice(None)):
    d = {k:v[mask] for k,v in data.items()}
    maps = d.pop('map')
    counts = {k:int(v.sum()) for k,v in d.items()}
    counts['maps'] = len(set(maps))
    counts['maps_with_run30'] = len(set(maps[d['run30'].astype(bool)]))
    return dict(games=len(d['ticks']), median_ticks=float(np.median(d['ticks'])), **counts,
                run_share=counts['run_ticks']/counts['ticks'],
                total_silent_share=counts['total_silent_ticks']/counts['ticks'])


def map_tails(data):
    # Exploratory: list all maps tied for most guaranteed 30-second gaps.
    ids = data['map']
    counts = np.bincount(ids[data['run30'].astype(bool)], minlength=124)
    return {int(m):summary(data, ids==m) for m in np.flatnonzero(counts == counts.max())}


def bootstrap(blocks, rng):
    # (training seed, scenario, leg, metric); reuse indices across matched matchups.
    fields = ('run30','run60','run90','run30_pre_cutoff','late','never_close','credit_games','run_ticks','total_silent_ticks','ticks')
    x = np.stack([[s[k] for k in fields] for s in blocks],axis=0).transpose(0,2,1)
    x = x.reshape(len(blocks),-1,2,len(fields)).sum(axis=2)
    n = x.shape[1]
    bs = np.zeros((REPS,len(fields)),dtype=np.int64)
    for block in x:
        for start in range(0, REPS, 100):
            ids = rng.integers(n, size=(100,n))
            bs[start:start+100] += block[ids].sum(axis=1)
    rates = bs[:,:-1]/(2*n*len(blocks))
    rates[:,-2:] = bs[:,-3:-1] / bs[:,[-1]]
    names = fields[:-3] + ('run_share','total_silent_share')
    return dict(zip(names, np.quantile(rates,[.025,.975],axis=0).T.round(6).tolist(),strict=True))


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    hashes, results = {}, {}
    maps = json.loads(read(ROOT / 'native/data/map-sets.json', hashes))['all-124']
    assert maps == list(range(124))
    weights = models(hashes)
    for i, (track, matches) in enumerate(TRACKS.items()):
        schedules = [schedule(track, j, maps) for j in range(len(SEEDS))]
        for a,b in matches:
            label = ('order_' if track=='order' else '') + f'{a}-0_vs_{b}-0'
            blocks = [load(f'{label}_{seed}', weights[a,seed],weights[b,seed], *sch, hashes)
                      for seed,sch in zip(SEEDS,schedules,strict=True)]
            all_rows = {k:np.concatenate([s[k] for s in blocks]) for k in blocks[0]}
            late = all_rows['late'].astype(bool)
            results[label] = dict(all=summary(all_rows), late=summary(all_rows,late),
                                  earlier=summary(all_rows,~late), most_run30_maps=map_tails(all_rows),
                                  by_seed={seed:summary(s) for seed,s in zip(SEEDS,blocks,strict=True)},
                                  interval95=bootstrap(blocks,np.random.default_rng(BOOT+i)))
    print(json.dumps(dict(numpy=np.__version__, bootstrap_base=BOOT, reps=REPS,
                          sha256=hashes, matches=results),indent=2,sort_keys=True))


if __name__ == '__main__':
    main()
