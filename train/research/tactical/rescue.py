"""T01: closed-loop simulator-only rescue, not a live agent."""
import argparse
import ctypes as C
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import secrets
import shutil
import signal
import sys
import tempfile
import time

if not __debug__ or not sys.dont_write_bytecode:
    raise RuntimeError('requires -B and assertions')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT/'native/artifacts/rl'
OUT = ART/'tactical01'
LIB = ART/'menu00/x01.so'
Q32 = ROOT/'native/target-q32/release/libbopl_sim.so'
for key in list(os.environ):
    if key.startswith('BOPL'):
        del os.environ[key]
os.environ.update(BOPL_RESEARCH_LIBRARY=str(LIB), BOPL_RL_BACKEND='rust', BOPL_RL_INPROC_SPARE='0',
                  BOPL_RL_WORLDS_PER_RUNTIME=str(1 << 20), BOPL_QUIET_OVERFLOW='1',
                  BOPL_RL_FORM_BODY='0', BOPL_RL_NO_RECORD='1', BOPL_RL_ABILITY_SPAWNS='0')
sys.path.insert(0, str(HERE.parent/'rank_transfer'))
import numpy as np
import trial as x
import environment

from score_t01 import pick, tape, BASE, ARMS, DEALS, N, analyze, validate_group
SMOKE = '6a9ce478e2a404860b9b0a70ef226154cc7d8af368e13a986d4b6f98cee56fe5'
CAP = 12600


def guard():
    assert os.sched_getaffinity(0) == {8} and os.nice(0) >= 15 and len(os.listdir('/proc/self/task')) == 1
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and os.environ['BOPL_RL_FORM_BODY'] == '0'
    assert environment.selected_game().resolve() == Q32.resolve()
    for folder in [ROOT,HERE,OUT,ART,*(ART/k for k in ('horizon01','teacher_screen01','defense01',
            'response01','single01','mirror01','mirror01/panel','mature_duel01'))]:
        assert not (folder/'PAUSE').exists(), f'paused: {folder}'
    assert shutil.disk_usage(ART).free > 28 * 2**30
    assert int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0]) > 4*2**20


class Forecast:
    def __init__(self, lib):
        self.api = C.CDLL(str(lib))
        self.api.valid_live.argtypes = [C.c_void_p]
        self.api.valid_live.restype = C.c_int
        self.api.forecast.argtypes = [C.c_void_p, C.POINTER(C.c_void_p), C.c_int, C.c_void_p, C.c_int, C.c_int, C.c_void_p]
        self.api.forecast.restype = C.c_int
        self.api.exchange.argtypes = [C.c_void_p, C.c_int, C.c_void_p]
        self.api.exchange.restype = None
        self.api.bopl_rl_state.argtypes = [C.c_void_p]
        self.api.bopl_rl_state.restype = C.POINTER(environment.State)
        self.api.bopl_rl_close.argtypes = [C.c_void_p]
        self.api.bopl_rl_close.restype = None
        self.reuse = C.c_void_p()

    def close(self):
        if self.reuse.value:
            self.api.bopl_rl_close(self.reuse)
            self.reuse = C.c_void_p()

    def __call__(self, env, side, acts, chunk=4):
        acts = np.ascontiguousarray(acts, np.int32).reshape(-1,3)
        out = np.empty_like(acts)
        rc = self.api.forecast(env.handle, C.byref(self.reuse), side, acts.ctypes.data,
                               len(acts), chunk, out.ctypes.data)
        if rc:
            raise RuntimeError(f'forecast {rc} at tick {env.state.header.episode_ticks}')
        return out


def play(bundle, f, side, arm, audit=False):
    guard()
    models, proxy, menu, forecast = bundle
    state, rng = proxy.initial(), x.stream(f, side, 0)
    uniforms = tape(f['policy'], side)
    start = proxy.calls
    actions = np.empty((2,3), np.float32)
    history = hashlib.sha256()
    n = sd = branches = ticks = 0
    trace, losses, latency = [], [], []
    poison = np.full(3, np.nan, np.float32)
    with x.game(models, f, side) as (env, rival, _):
        assert forecast.api.valid_live(env.handle)
        assert env.state.header.warmup_ticks == 240 and not env.state.header.sudden_death
        while not env.ended:
            assert env.state.header.episode_ticks == 4*n < 10800
            begin = time.monotonic_ns()
            obs, mask = env.rows[side].copy(), env.mask[side].copy()
            if audit:
                other = env.rows[1-side].copy()
                env.rows[1-side].fill(np.nan)
                obs[x.seat.TRUTH] = np.nan
                forecast.api.exchange(env.handle, 1-side, poison.ctypes.data)
            obs[x.seat.TRUTH] = 0
            row, state, _, _ = proxy.step(obs, state)
            raw, rng = menu.raw(row, mask, rng)
            chosen = raw
            if arm != 'R' or audit:
                first = forecast(env,side,raw)
                branches += 1
                ticks += int(first[0,1])
                if first[0,0] == -1 or (audit and n < 4):
                    options, _ = menu.build(row, mask, raw, x.decision_key(f['policy'], n, side))
                    assert np.array_equal(options[0], raw) and len(set(map(tuple, options))) == 4
                    result = np.vstack((first, forecast(env,side,options[1:])))
                    branches += 3
                    ticks += int(result[1:,1].sum())
                    if audit:
                        assert np.array_equal(result,forecast(env,side,options[::-1],1)[::-1])
                        assert np.array_equal(first,forecast(env,side,options[[0,0]])[1:])
                    if first[0,0] == -1:
                        scores = result[:,0].tolist()
                        idx = pick(scores, arm, uniforms[n])
                        losses.append([n, scores, idx])
                        chosen = options[idx]
            latency.append(time.monotonic_ns()-begin)
            actions[side] = chosen
            if audit:
                forecast.api.exchange(env.handle, 1-side, poison.ctypes.data)
                env.rows[1-side][:] = other
            actions[1-side] = rival.act(1-side)
            x.step(env,actions,history)
            h = env.state.header
            assert forecast.api.valid_live(env.handle)
            if h.sudden_death and not sd:
                sd = h.episode_ticks
            trace.append((raw.tobytes(),rng,hashlib.sha256(state).digest(),actions[1-side].tobytes(),
                          chosen.tobytes(),history.digest()))
            n += 1
        c = rival.counters()
        assert proxy.calls-start == n == c['decisions'] and not c['rollouts'] and c['forward_rows']==2*n
        forecast.close()
        return dict(seed=f['seed'], level=f['level'], side=side, kits=env.loadouts, decisions=n,
                    flags=h.flags, ticks=h.episode_ticks, sd=sd, players=[p.flags for p in env.state.players[:2]],
                    losses=losses, branches=branches, fork_ticks=ticks, overflow=env.observation_overflow,
                    history=history.hexdigest()), trace, latency


def prefix(a,b):
    for t,u in zip(a,b):
        assert t[:4] == u[:4]
        if t[4] != u[4]:
            return
        assert t[5] == u[5]
    assert len(a)==len(b)


def latch_test(forecast, f):
    def wire(s):
        return (bytes(s.header), bytes(s.players[0]), bytes(s.players[1]),
                tuple(map(bytes,s.entities[:s.header.entity_count])),
                tuple(map(bytes,s.slimes[:s.header.slime_count])))

    for index, duration in enumerate((1,2,4,8,16)):
        lineup = dict(fixed=[2,4,14],pool=[],lineups=[f['mine']+f['theirs']],no_dup=False,mirror_share=0.)
        with environment.Environment(seed=f['seed'],map_id=f['level'],delay=0,limit=10800,loadouts=lineup) as env:
            for p in range(2):
                env.set_actflags(p,0)
                env.set_layout(p,4,ablate=112)
            assert forecast.api.valid_live(env.handle)
            expected = {}
            for n in range(7):
                action = [64,2 if n<duration else 0,index if n==0 else 0]
                if n==0 or (n==1 and duration>1):
                    assert forecast(env,0,action).tolist()==[[0,24,4]]
                    expected[n+6] = wire(forecast.api.bopl_rl_state(forecast.reuse).contents)
                x.step(env,np.asarray([action,[0,0,0]],np.float32),hashlib.sha256())
                if n+1 in expected:
                    assert wire(env.state)==expected[n+1], (index,n)
            forecast.close()
    print('all 5 hold lengths and 4 existing latches match six real q32 decisions')


def smoke(bundle):
    f = dict(seed=BASE-741, policy=8325237, level=6, mine=[4,2,14],
             theirs=x.x.s.KITS['close-brawl'][0], opponent='close-brawl')
    latch_test(bundle[3], f)
    summaries = []
    for side in (0,1):
        ref, _ = x.play(bundle[:3], f, side, 'R', None, audit=True)
        raw, tr, _ = play(bundle,f,side,'R')
        assert raw['history']==ref['history']
        discard, check, _ = play(bundle,f,side,'R',True)
        assert check==tr and discard['history']==raw['history']
        group = {}
        traces = [tr]
        for arm in ARMS:
            tic = time.process_time()
            r, t, latency = play(bundle,f,side,arm)
            print('smoke seat',side,arm,'decisions',len(t),'CPU s',round(time.process_time()-tic,3),
                  'p50/95/99 ms',np.round(np.percentile(latency,[50,95,99])/1e6,3))
            for u in traces:
                prefix(t,u)
            traces.append(t)
            if arm!='R':
                dup, v, _ = play(bundle,f,side,arm,True)
                for field in ('branches','fork_ticks'):
                    dup[field] = r[field]  # discard-only extra smoke branches
                assert r==dup and t==v
            summaries.append(r)
            group[arm] = r
        validate_group(group,f,side)
    assert x.x.pin(summaries)==SMOKE, x.x.pin(summaries)
    print('smoke digest',SMOKE)


def plan(lib):
    assert x.seat.TRUTH == slice(4764,4812)
    old = x.x.lock(LIB)
    assert old['binding']=='fac43bf7487d92d36bd8d15397ed3198b1d5d1b30c9c7a14432e7c837040ce23'
    assert x.x.digest(Q32)=='4a955ebe9fa1cf50a8dbc12112f7c4b82e35dcf65cad092246c4ed89094f34da'
    rng = np.random.default_rng([BASE,100])
    fs = [dict(f,policy=int(rng.integers(1,2**32))) for j in range(DEALS)
          for f in x.x.fixtures(BASE+1000*j,124)]
    assert len(fs)*2==N
    for k in ('seed','policy'):
        seen = [f[k] for f in old['dev']+old['test']+fs]
        assert len(set(seen))==len(seen)
    paths = [HERE/name for name in ('rescue.py','score_t01.py','forecast.c','start.sh','PLAN.md')]
    return dict(fixtures=fs,cap=CAP,smoke=SMOKE,library=x.x.digest(lib),x01=x.x.pin(old),
                sha256={str(p.relative_to(ROOT)):x.x.digest(p) for p in [*paths,LIB,Q32]})


def save(name,data):
    with tempfile.NamedTemporaryFile('w',dir=OUT) as tmp:
        json.dump(data,tmp,sort_keys=True,separators=(',',':'),allow_nan=False)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name,OUT/name)


def timing(hist):
    cum = np.cumsum(hist)
    if not cum[-1]:
        return dict(n=0,percentiles_us_floor_capped=None,over_16667us=0)
    return dict(n=int(cum[-1]), percentiles_us_floor_capped=[int(np.searchsorted(cum,cum[-1]*p))
                for p in (.50,.95,.99,.999)], over_16667us=int(hist[16667:].sum()))


def run(bundle, lib, data, start):
    guard()
    OUT.mkdir()
    save('inputs.json',data)
    inputs = x.x.digest(OUT/'inputs.json')
    hist = {a:np.zeros(100001,np.int64) for a in ARMS}
    triggered = {a:np.zeros_like(hist[a]) for a in 'TU'}
    with (OUT/'games.jsonl').open('x',buffering=1) as ledger:
        for i,f in enumerate(data['fixtures']):
            for side in (0,1):
                group, traces = {}, []
                for arm in secrets.SystemRandom().sample(ARMS,len(ARMS)):
                    r, t, lat = play(bundle,f,side,arm)
                    for u in traces:
                        prefix(t,u)
                    traces.append(t)
                    group[arm] = r
                    times = np.minimum(np.array(lat)//1000,100000)
                    np.add.at(hist[arm],times,1)
                    if r['losses']:
                        np.add.at(triggered[arm],times[[record[0] for record in r['losses']]],1)
                validate_group(group,f,side)
                print(json.dumps(group,allow_nan=False,separators=(',',':')),file=ledger)
            if (i+1)%16==0:
                print('T01',6*(i+1),'/',3*N,'CPU s',round(time.process_time()-start,2))
        os.fsync(ledger.fileno())
    guard()
    assert plan(lib)==data and inputs==x.x.digest(OUT/'inputs.json')
    elapsed = time.process_time()-start
    assert elapsed < CAP
    save('receipt.json',dict(pin=x.x.pin(data), games=x.x.digest(OUT/'games.jsonl'), inputs=inputs,
                             cpu=elapsed,triggered={k:timing(v) for k,v in triggered.items()},
                             ordinary={k:timing(hist[k]-v) for k,v in triggered.items()},
                             latency={k:timing(v) for k,v in hist.items()}))


def verify(data):
    receipt = json.loads((OUT/'receipt.json').read_bytes())
    assert receipt['pin']==x.x.pin(data) and 0<receipt['cpu']<CAP
    assert receipt['inputs']==x.x.digest(OUT/'inputs.json') and json.loads((OUT/'inputs.json').read_bytes())==data
    raw = (OUT/'games.jsonl').read_bytes()
    assert receipt['games']==hashlib.sha256(raw).hexdigest()
    groups = [json.loads(row) for row in raw.splitlines()]
    for a in ARMS:
        assert receipt['latency'][a]['n']==sum(g[a]['decisions'] for g in groups)
    for a in 'TU':
        triggers = receipt['triggered'][a]['n']
        assert triggers==sum(len(g[a]['losses']) for g in groups)
        assert receipt['ordinary'][a]['n']+triggers==receipt['latency'][a]['n']
    result = analyze(data['fixtures'],groups)
    print(json.dumps(dict(receipt=receipt,report=result),allow_nan=False,indent=2))


def main():
    start = time.process_time()
    parser = argparse.ArgumentParser()
    parser.add_argument('lib', type=Path)
    parser.add_argument('mode', choices=['smoke','check','run','verify'])
    parser.add_argument('--pin')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, open(__file__) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        environment.configure(Path(tmp), Q32)
        guard()
        budget = CAP if args.mode=='run' else 240
        resource.setrlimit(resource.RLIMIT_CPU,(budget,budget))
        signal.alarm(2*budget)
        data = plan(args.lib)
        if args.mode=='check':
            print(x.x.pin(data))
            return
        if args.mode!='smoke':
            assert args.pin==x.x.pin(data)
        if args.mode=='verify':
            return verify(data)
        if args.mode=='run':
            assert not OUT.exists()
        models = {k:x.r01.load(p,library=str(LIB))[0] for k,p in x.x.s.MODELS.items()}
        for m in models.values():
            assert x.r01.writer_ablation(m)==112 and m.aim_ar and m.aim_fourier==4 and not m.actflags
        # writer_ablation() enables FORM export on these weights; disable before any world opens.
        os.environ["BOPL_RL_FORM_BODY"] = "0"
        guard()
        bundle = models, x.Proxy(models['candidate']), x.Menu(x.LIB), Forecast(args.lib)
        smoke(bundle)
        print('smoke CPU s',time.process_time()-start)
        if args.mode=='run':
            run(bundle,args.lib,data,start)


if __name__ == '__main__':
    main()
