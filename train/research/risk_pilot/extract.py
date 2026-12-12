"""RP01. Rehydrate only closed T01 T histories; no teacher forks or new games."""
import hashlib
import io
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import re
import shutil
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT / 'native/artifacts/rl'
SRC = ART / 'tactical01'
OUT = HERE / '.data'
PINS = {
    'inputs.json': 'efbb88f2a558e5ccb8c02bde374ee943cae9b643fd463f5388b57485adef870d',
    'games.jsonl': '6dbcb11657af7d4dc2095c4f796312dd08194fc778b405d2641df4fec10f7a8d',
    'receipt.json': 'fb99d45232a0741b113bf76dcbeb26ba21bb2765b459f6ade830b9bf3c289c87',
}
SEED = 82481031
THIN = 64
MAPS = np.random.default_rng(SEED).permutation(124).tolist()
SPLIT = {m: ('train' if i < 80 else 'cal' if i < 100 else 'test') for i, m in enumerate(MAPS)}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def guard():
    if not __debug__ or not sys.dont_write_bytecode:
        raise RuntimeError('Use run.sh; requires assertions')
    assert os.sched_getaffinity(0) == {7} and os.nice(0) == 19
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    # This CUDA-linked torch build registers one driver helper on first CPU backward,
    # even with no visible devices. No extra compute thread or CUDA context is allowed.
    torch = sys.modules.get('torch')
    if torch is not None:
        assert not torch.cuda.is_initialized() and torch.get_num_threads() == 1
    extra = set(os.listdir('/proc/self/task')) - {str(os.getpid())}
    if extra:
        assert torch is not None and len(extra) == 1
        tid = int(next(iter(extra)))
        assert re.fullmatch(r'cuda[0-9a-f]{11}', Path(f'/proc/self/task/{tid}/comm').read_text().strip())
        assert os.sched_getaffinity(tid) == {7} and os.getpriority(os.PRIO_PROCESS,tid) == 19
    assert all(os.environ[k+'_NUM_THREADS'] == '1' for k in ('OPENBLAS','OMP','MKL','RAYON','NUMEXPR'))
    assert shutil.disk_usage(HERE).free > 28 * 2**30
    for d in (ROOT, ART, HERE.parent, HERE, OUT, SRC, HERE.parent/'tactical', ART/'menu00'):
        assert not (d/'PAUSE').exists(), d


def source():
    guard()
    blobs = {k:(SRC/k).read_bytes() for k in PINS}
    assert {k:digest(v) for k,v in blobs.items()} == PINS
    meta = json.loads(blobs['inputs.json'])
    for name, h in meta['sha256'].items():
        assert digest((ROOT/name).read_bytes()) == h, name
    fs = meta['fixtures']
    rows = [json.loads(line)['T'] for line in blobs['games.jsonl'].splitlines()]
    assert len(rows) == 1984 == len(fs)*2
    assert sum(r['decisions'] for r in rows) == 2112873
    assert sum(len(r['losses']) for r in rows) == 6993
    assert sum(bool(j) for r in rows for _,_,j in r['losses']) == 2171
    games = []
    for i, r in enumerate(rows):
        f = fs[i//2]
        assert (r['side'],r['level'],r['seed']) == (i%2,f['level'],f['seed'])
        assert r['kits'][i%2] == f['mine'] and r['kits'][1-i%2] == f['theirs']
        games.append((i, f, i%2, r))
    pin, plan = provenance()
    assert meta['x01'] == plan['x01']
    return pin, plan, games


def provenance():
    # Computing the experiment pin does not touch any replay or held-out shard.
    guard()
    code = {p.name:digest(p.read_bytes()) for p in HERE.iterdir() if p.suffix in ('.py','.sh','.md')}
    plan = dict(t01=PINS, splits=SPLIT, seed=SEED, thin=THIN, code=code,
                numpy=np.__version__, torch=version('torch'), python=sys.version,
                x01='ceb55aff808480dbc7bedcd06d82fcc61d363f65ad93156092a4ce62c1f04239')
    return digest(encoded(plan)), plan


def load(plan, scratch):
    # Import only the locked X01 actor, evaluator and fixed-opponent infrastructure.
    lib = ART/'menu00/x01.so'
    q32 = ROOT/'native/target-q32/release/libbopl_sim.so'
    assert not any(k.startswith('BOPL') for k in os.environ)
    os.environ.update(BOPL_RESEARCH_LIBRARY=str(lib), BOPL_RL_BACKEND='rust', BOPL_RL_INPROC_SPARE='0',
                      BOPL_RL_WORLDS_PER_RUNTIME=str(1 << 20), BOPL_QUIET_OVERFLOW='1',
                      BOPL_RL_FORM_BODY='0', BOPL_RL_NO_RECORD='1', BOPL_RL_ABILITY_SPAWNS='0')
    sys.path.insert(0, str(HERE.parent/'rank_transfer'))
    import trial as x
    import environment
    assert x.x.pin(x.x.lock(lib)) == plan['x01']
    environment.configure(scratch, q32)
    assert environment.selected_game().resolve() == q32.resolve()
    models = {k:x.r01.load(p,library=str(lib))[0] for k,p in x.x.s.MODELS.items()}
    for m in models.values():
        assert x.r01.writer_ablation(m)==112 and m.aim_ar and m.aim_fourier==4 and not m.actflags
    os.environ['BOPL_RL_FORM_BODY'] = '0'
    assert x.seat.TRUTH == slice(4764,4812)
    return x, models, x.Proxy(models['candidate']), x.Menu(x.LIB)


def encode(obs, y, menu, logp):
    """Pre-choice data only. No option rank, teacher, opponent packet or world key."""
    assert obs.shape == (4836,) and not obs[4764:4812].any() and y.shape == (512,)
    assert menu.shape == logp.shape == (4,3) and len(set(map(tuple,menu))) == 4
    assert (menu >= 0).all() and (menu < [256,16,5]).all()
    context = np.concatenate((y, obs[:492], obs[4812:]))
    assert np.isfinite(context).all() and np.isfinite(logp).all()
    return context, menu.copy(), logp.copy()


def keep_mask(i, n, losses, split):
    # Draw for every decision, independently of policy RNG and case membership.
    keep = np.ones(n, dtype=bool)
    assert split in ('train','cal','test','dense')
    if split == 'train':
        keep = np.random.default_rng([SEED, i, 1]).integers(THIN, size=n) == 0
        keep[list(losses)] = True
    return keep


def targets(times, losses):
    # Unknown alternative outcomes for non-loss roots are never treated as safe.
    scores = np.full((len(times),4), -2, dtype=np.int8)
    kind = np.zeros(len(times), np.int8)
    for j,n in enumerate(times):
        if n in losses:
            forecast, chosen = losses[n]
            assert 0 <= chosen < 4 and len(forecast)==4 and forecast[0]==-1 and set(forecast)<={-1,0,1}
            assert forecast[chosen]==max(forecast) and bool(chosen)==(max(forecast)>-1)
            scores[j] = forecast
            kind[j] = 2 if chosen else 1
    return kind, scores


def replay(bundle, i, f, side, r, split):
    guard()
    x, models, proxy, menu = bundle
    state, rng = proxy.initial(), x.stream(f, side, 0)
    actions = np.empty((2,3), np.float32)
    history = hashlib.sha256()
    losses = {n:(v,j) for n,v,j in r['losses']}
    assert len(losses)==len(r['losses']) and all(0<=n<r['decisions'] for n in losses)
    keep = keep_mask(i, r['decisions'], losses, split)
    times = np.flatnonzero(keep)
    ctx = np.empty((len(times),1028),np.float32)
    menus = np.empty((len(times),4,3),np.uint8)
    logps = np.empty((len(times),4,3),np.float32)
    n = k = 0
    with x.game(models, f, side) as (env, rival, _):
        while not env.ended:
            if not n%512:
                guard()
            assert env.state.header.episode_ticks == n*4 and n < len(keep)
            obs, mask = env.rows[side].copy(), env.mask[side].copy()
            obs[4764:4812] = 0
            row, state, y, _ = proxy.step(obs, state)
            raw, rng = menu.raw(row, mask, rng)
            actions[side] = raw
            if keep[n]:
                options, logp = menu.build(row, mask, raw, x.decision_key(f['policy'], n, side))
                assert np.array_equal(options[0],raw) and times[k] == n
                ctx[k],menus[k],logps[k] = encode(obs, y, options, logp)
                k += 1
                if n in losses:
                    actions[side] = options[losses[n][1]]  # drive the archived T path only
            actions[1-side] = rival.act(1-side)
            x.step(env,actions,history)
            n += 1
        assert history.hexdigest()==r['history'] and n==r['decisions'] and k==len(times)
        assert env.state.header.episode_ticks==r['ticks'] and env.state.header.flags==r['flags']
        assert env.observation_overflow==r['overflow'] and rival.counters()['decisions']==n
    kind, scores = targets(times, losses)
    return dict(context=ctx, menu=menus, logp=logps, kind=kind, scores=scores, decision=times)


def index(pin, seal):
    current, plan = provenance()
    assert current == pin and (OUT/'plan.json').read_bytes() == encoded(plan)
    raw = (OUT/'closed.json').read_bytes()
    assert digest(raw) == seal
    manifest = json.loads(raw)
    assert manifest['pin'] == pin
    raw = (SRC/'inputs.json').read_bytes()
    assert digest(raw) == PINS['inputs.json']
    fs = json.loads(raw)['fixtures']
    paths = {i:f"{SPLIT[fs[i//2]['level']]}/{i:04d}.npz" for i in range(len(fs)*2)}
    assert set(manifest['files']) == set(paths.values()) and len(paths) == 1984
    return fs, paths, manifest['files']


def read_split(split, pin, seal):
    """Yield (map, track, seat, overflow), feature pair, target pair. No unrelated labels."""
    assert split in ('train','cal','test')
    fs, paths, files = index(pin, seal)
    for i, path in paths.items():
        f = fs[i//2]
        if SPLIT[f['level']] != split:
            continue
        guard()
        data = (OUT/path).read_bytes()
        assert digest(data) == files[path]
        with np.load(io.BytesIO(data), allow_pickle=False) as a:
            assert set(a.files) == {'context','menu','logp','decision','kind','scores','overflow','length'}
            times, kind, scores = a['decision'], a['kind'], a['scores']
            length, overflow = int(a['length']), int(a['overflow'])
            assert 0 < length <= 2700 and overflow >= 0
            assert kind.shape == times.shape == (len(times),) and kind.dtype == np.int8
            assert scores.shape == (len(times),4) and scores.dtype == np.int8
            assert (times >= 0).all() and (times < length).all()
            assert np.array_equal(times, np.flatnonzero(keep_mask(i, length, times[kind>0], split)))
            assert np.isin(kind, [0,1,2]).all() and (scores[kind==0] == -2).all()
            assert (scores[kind==1] == -1).all() and (scores[kind==2,0] == -1).all()
            assert np.isin(scores[kind==2], [-1,0,1]).all() and (scores[kind==2].max(axis=1) >= 0).all()
            ctx, menu = a['context'], a['menu']
            assert ctx.shape == (len(times),1028) and ctx.dtype == np.float32 and np.isfinite(ctx).all()
            assert menu.shape == (len(times),4,3) and menu.dtype == np.uint8 and (menu < [256,16,5]).all()
        yield (f['level'], f['track'], i%2, overflow), (ctx,menu), (kind,scores)


def main():
    pin, plan = provenance()
    args = sys.argv[1:]
    if args == ['pin']:
        print(pin)
        return
    smoke = args == ['smoke']
    if not smoke and args != ['extract','--pin',pin]:
        raise SystemExit('Usage: run.sh pin | smoke | extract --pin PIN')
    resource.setrlimit(resource.RLIMIT_CPU, (120,120) if smoke else (4500,4500))
    verified, _, games = source()
    assert verified == pin
    if smoke:
        # First two training games in schedule order; never touch calibration or test features.
        games = [g for g in games if SPLIT[g[1]['level']]=='train'][:2]
    else:
        OUT.mkdir(mode=0o700)
        (OUT/'plan.json').write_bytes(encoded(plan))
        for split in set(SPLIT.values()):
            (OUT/split).mkdir()
    files = {}
    with tempfile.TemporaryDirectory(dir=HERE,prefix='.scratch') as tmp:
        bundle = load(plan, Path(tmp))
        start = time.process_time()
        for game in games:
            i, f, _, r = game
            split = SPLIT[f['level']]
            arr = replay(bundle,*game,split)
            if smoke:
                dense = replay(bundle,*game,'dense')
                for k,v in arr.items():
                    assert np.array_equal(v,dense[k][arr['decision']]), k
                print('identical history and sparse/dense features:',i,r['decisions'],len(arr['kind']))
            else:
                path = OUT/split/f'{i:04d}.npz'
                with path.open('xb') as fd:
                    np.savez(fd,**arr,overflow=r['overflow'],length=r['decisions'])
                files[str(path.relative_to(OUT))] = digest(path.read_bytes())
        print('replay CPU seconds:', round(time.process_time()-start,3))
        x = bundle[0]
        assert x.x.pin(x.x.lock(ART/'menu00/x01.so')) == plan['x01']
    assert source()[0] == pin
    if not smoke:
        assert len(files)==1984
        with (OUT/'closed.json').open('xb') as fd:
            fd.write(encoded(dict(pin=pin, files=files)))
        print('seal:', digest((OUT/'closed.json').read_bytes()))


if __name__=='__main__':
    main()
