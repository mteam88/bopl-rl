"""Forward-only, history-matched observer sensitivity during stock D0 self-play."""
from collections import Counter
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'scene_effect'))
import probe as p
from check import ART, ROOT, L, compare, ne, np, slots, snapshot
from evaluation_protocol import loadout_kits, loadout_pool, MAP_COUNT
from probe import native, torch

KITS = ROOT/'native/data/lineups-human-mix.txt'
BASE = 81792100
LIMIT = 256
DYNAMIC = [4, 6, 7, 8, 9, 13]


def build(tmp):
    lib = Path(tmp)/'active.so'
    subprocess.run(['cc', '-O2', '-std=c11', '-Wall', '-Wextra', '-Werror', '-Wno-unused-function',
                    '-fPIC', '-shared', '-Itrain', '-Isim/abi', HERE/'active.c', 'sim/abi/bopl_rl.c',
                    '-lm', '-lpthread', '-ldl', '-Wl,-z,defs', '-o', lib], check=True, cwd=ROOT)
    api = C.CDLL(str(lib))
    ptr, i = C.c_void_p, C.c_int
    api.track_new.argtypes, api.track_new.restype = [i, i], ptr
    api.track_free.argtypes, api.track_free.restype = [ptr], None
    api.track_advance.argtypes, api.track_advance.restype = [ptr, i, i, i], i
    api.track_row.argtypes = [ptr, C.POINTER(ne.State), i, ptr, ptr, C.c_size_t, C.c_size_t]
    api.track_row.restype = i
    return api


def cases(smoke):
    rng = np.random.Generator(np.random.PCG64(BASE))
    pool = loadout_pool('all-1')
    authored = loadout_kits(KITS)
    assert len(pool) == 35 and len(authored) == 21 and all(19 not in kit for kit in authored)
    for num in range(96):
        map_id = int(rng.integers(MAP_COUNT))
        if num < 64:
            name = 'random'
            kits = rng.choice(pool, (2,3)).tolist()
        else:
            name = 'enriched'
            fade = rng.choice([a for a in pool if a != 19], 2).tolist()
            fade.insert(int(rng.integers(3)), 19)
            kits = [fade, list(authored[rng.integers(len(authored))])]
            if num%2:
                kits.reverse()
        if not smoke or num in (0, 64, 65):
            yield name, BASE+num, map_id, kits


def checked(api, tracker, state, raw, mask):
    row, m = np.empty_like(raw), np.empty_like(mask)
    def encode(filtering):
        hidden = api.track_row(tracker, C.byref(state), filtering, row.ctypes.data, m.ctypes.data,
                               row.size, m.size)
        assert hidden in (0, 1) and np.array_equal(m, mask) and np.isfinite(row).all()
        return hidden
    hidden = encode(False)
    compare(raw, row)
    assert encode(True) == hidden
    if hidden:
        compare(slots(raw, True), slots(row, True))
        assert not len(slots(row, False)) and not row[p.TRUTH].any()
    else:
        compare(raw, row)
    return hidden, row


def rival(row):
    block = row[L.V4_SLOT_OFFSET:L.V4_ENTITY_OFFSET].reshape(-1,L.V4_SLOT_FEATURES)
    for r in block:
        if r[0] == 1 and r[1] == 0:
            yield (int(r[3]*2), int(r[L.V4_SLOT_ABILITY_ID])), r


def visible_cache(row):
    # No stable per-slime key is present in the encoded slots.
    # Ambiguous keys in the last visible row are not frozen.
    keys = Counter(key for key, _ in rival(row))
    return {k:(r.copy(), float(row[0])) for k,r in rival(row) if keys[k] == 1}


def freeze(views, seat, cache, counts):
    row, active, clock = (views[name][seat] for name in ('freeze','active','clock'))
    before = row.copy()
    for k,r in rival(row):
        counts['hidden_rival_slots'] += 1
        if k in cache:
            counts['matched_slots'] += 1
            r[DYNAMIC] = cache[k][0][DYNAMIC]
    for k,r in rival(active):
        if k in cache:
            r[8:10] = cache[k][0][8:10]  # active and Bow charge only
    # Post-smoke exploratory baseline: assume no new casts and advance time
    # from last-visible progress and cooldown. The writer clamps at 60s;
    # a saturated Invisibility slot represents a 10,000s disabled sentinel
    # (native/src/rollout/mod.rs, ABILITY_INVISIBILITY).
    for k,r in rival(clock):
        if k not in cache:
            continue
        old, at = cache[k]
        elapsed = (float(clock[0])-at)*120
        assert elapsed >= 0
        counts['clock_cooldown_diff_slots'] += int(r[5] != old[5])
        r[5] = old[5]
        sentinel = old[5] == 1 and k[1] == 19
        counts['clock_saturated_19_slots'] += int(sentinel)
        cd = 10000. if sentinel else float(old[5])*60
        timer = float(old[4])*cd + elapsed
        r[4] = min(1.,timer/cd) if cd else 0.
        r[6:8] = timer >= cd, timer > cd
        r[8:10] = old[8:10]
        r[13] = min(1.,max(0.,cd-timer)/10)
    counts['clock_maxdiff_gt_1e-4'] += int(np.max(np.abs(before-clock)) > 1e-4)
    counts['active_changed'] += int(not np.array_equal(before,active))
    counts['freeze_changed'] += int(not np.array_equal(before,row))


def effects(model, h, raw, views, mask, hidden, next_h, samples):
    # Re-run all views with identical batch size and the stock pre-choice state.
    previous = h.clone()
    stock, check_h = model.step_raw(torch.from_numpy(raw), h)
    assert torch.equal(next_h, check_h)
    baseline = {i:p.law(model,stock[i:i+1],mask[i]) for i in range(2) if hidden[i]}
    for label, rows in views.items():
        changed, _ = model.step_raw(torch.from_numpy(rows), h)
        for seat in range(2):
            if not hidden[seat]:
                assert torch.equal(stock[seat], changed[seat])
                continue
            a = baseline[seat]
            b = p.law(model, changed[seat:seat+1], mask[seat])
            samples[label].append(p.contrast(a,b))
    assert torch.equal(previous, h)


def play(api, model, seed, map_id, kits, samples):
    counts = Counter()
    config = dict(fixed=[2,4,14], lineups=[kits[0]+kits[1]], pool=[], no_dup=False, mirror_share=0.)
    gen = torch.Generator().manual_seed(seed+1000000)
    trackers = [api.track_new(seat, map_id) for seat in range(2)]
    cache, last_hidden = [{},{}], [False,False]
    try:
        assert all(trackers)
        with ne.Environment(seed=seed, map_id=map_id, delay=0, limit=10800, loadouts=config) as env:
            assert env.loadouts == kits
            for seat in range(2):
                env.set_actflags(seat, 0)
                env.set_layout(seat, 4, 112)
            if model:
                h = model.initial(2)
            for d in range(LIMIT if model else 20):
                if env.ended:
                    break
                state, raw = env.state, env.rows.copy()
                assert state.header.episode_ticks == 4*d
                orig = snapshot(state)
                raw[:, p.TRUTH] = 0
                views = {name:raw.copy() for name in ('scene','freeze','active','clock')}
                hidden = [False,False]
                for seat,t in enumerate(trackers):
                    mask = env.mask[seat]
                    hidden[seat], views['scene'][seat] = checked(api,t,state,raw[seat],mask)
                    counts['seat_decisions'] += 1
                    counts['masked'] += int(not mask.all())
                    counts['latched'] += int(mask[256:272].sum() == 1)
                    prev = raw[seat,L.V4_PREVIOUS_OFFSET:][:7]
                    active = int(not prev[0] or prev[3:].any())
                    counts['nonneutral_previous'] += active
                    if hidden[seat]:
                        counts['hidden'] += 1
                        counts['hidden_nonneutral_previous'] += active
                        counts['hidden_spells'] += int(not last_hidden[seat])
                        freeze(views,seat,cache[seat],counts)
                    else:
                        cache[seat] = visible_cache(raw[seat])
                last_hidden = hidden
                assert snapshot(state) == orig
                if model:
                    _,_,actions,next_h = native.decide(model, torch.from_numpy(raw), env.mask, h, gen)
                    if any(hidden):
                        effects(model,h,raw,views,env.mask,hidden,next_h,samples)
                    h, commands = next_h, actions.tolist()
                else:
                    commands = [[1+(33+d*13+seat*47)%255, 4 if not d or mask[256:272].sum()==1 else 0,
                                 2 if not d else 0] for seat,mask in enumerate(env.mask)]
                for seat,(a,b,dur) in enumerate(commands):
                    mask = env.mask[seat]
                    assert mask[a] and mask[256+b] and mask[272+dur]
                    assert not api.track_advance(trackers[seat],a,b,dur)
                    counts['long_hold'] += int(dur > 0)
                    counts['nonneutral'] += int(bool(a or b))
                env.step(commands)
            counts['censored_games'] = int(not env.ended)
            counts['games'] = 1
            counts['games_with_19'] = int(any(19 in kit for kit in kits))
            counts['games_exposed'] = int(bool(counts['hidden']))
            return counts
    finally:
        for t in trackers:
            api.track_free(t)


def summarize(samples, total):
    if not samples:
        return {}
    ans = {}
    for key in samples[0]:
        a = np.array([x[key] for x in samples])
        ans[key] = dict(hidden_mean=float(a.mean()), hidden_median=float(np.median(a)),
                        hidden_p90=float(np.quantile(a,.9)), hidden_max=float(a.max()),
                        all_mean=float(a.sum()/total))
    return ans


def bootstrap(games):
    # Percentile intervals from whole-game clusters, not independent ticks.
    # Resample each enriched caster seat separately to retain its fixed quota.
    rng = np.random.default_rng(BASE+97)
    groups = [games] if games[0][0] < BASE+64 else [games[::2], games[1::2]]
    totals = np.zeros((10000,7))
    for group in groups:
        x = np.array([g[4:] for g in group])
        totals += x[rng.integers(len(x),size=(10000,len(x)))].sum(axis=1)
    return {name:np.quantile(totals[:,j]/totals[:,0], [.025,.975]).tolist()
            for name,j in [('hidden',1),('scene',3),('freeze',4),('active',5),('clock',6)]}


def main(smoke):
    if not __debug__ or os.nice(0) < 15 or os.environ['CUDA_VISIBLE_DEVICES'] or os.sched_getaffinity(0) != {9}:
        raise RuntimeError('Run via run.sh with assertions enabled')
    files = [p.WEIGHTS, Path(str(p.WEIGHTS)+'.json'), native.LIBRARY, ART/'libbopl_research.so',
             p.SIMS['q32'], KITS, HERE/'active.c', HERE/'play.py', HERE/'run.sh', HERE.parent/'scene_effect/probe.py',
             HERE.parent/'public_scene/scene.c', HERE.parent/'public_scene/check.py', ROOT/'eval/native_policy.py',
             ROOT/'train/bopl_puffer.h', ROOT/'train/bopl_obs_v4.h', ROOT/'train/bopl_rows_v4.h']
    report = dict(sha256={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
                  numpy=np.__version__, torch=torch.__version__, base=BASE, limit=LIMIT)
    model, meta = native.load(p.WEIGHTS)
    assert meta['weights_sha256'] == p.MODEL_SHA and native.writer_ablation(model)==112
    assert not model.actflags and model.aim_ar and model.aim_fourier==4 and model.obs_size==L.OBS_STRIDE
    model.use_fast_path(value=False)
    os.environ['BOPL_RL_FORM_BODY'] = '0'
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        os.environ['TMPDIR'] = tmp
        ne.configure(tmp,p.SIMS['q32'])
        api = build(tmp)
        control = play(api,None,17440071,0,[[2,4,14]]*2,None)
        assert control['latched'] > 0 and control['masked'] > control['latched'] and not control['hidden']
        report['script_control'] = control
        panel = list(cases(smoke))
        for arm in ('random','enriched'):
            counts, samples, games = Counter(), dict(scene=[],freeze=[],active=[],clock=[]), []
            for name,seed,map_id,kits in panel:
                if name != arm:
                    continue
                start = counts['hidden']
                c = play(api,model,seed,map_id,kits,samples)
                counts.update(c)
                games.append([seed,map_id,*kits,c['seat_decisions'],c['hidden'],c['hidden_spells'],
                              *(sum(x['joint'] for x in v[start:]) for v in samples.values())])
            assert all(len(v) == counts['hidden'] for v in samples.values())
            report[arm] = dict(counts=counts, games=games, all_bootstrap95=bootstrap(games), **{
                k:summarize(s,counts['seat_decisions']) for k,s in samples.items()})
    print(json.dumps(report, allow_nan=False, sort_keys=True, indent=2))


if __name__ == '__main__':
    assert sys.argv[1:] in ([], ['--smoke'])
    main(bool(sys.argv[1:]))
