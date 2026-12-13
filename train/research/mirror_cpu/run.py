"""QM01: q32 CPU mirror diagnostic. A smoke reservation is not a scoring release."""
import argparse
from contextlib import ExitStack, contextmanager
import ctypes as C
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import struct
import sys
from tempfile import TemporaryDirectory, TemporaryFile, NamedTemporaryFile
import time

import design as d

HERE = Path(__file__).resolve().parent
if not __debug__ or not sys.dont_write_bytecode or os.getenv('CUDA_VISIBLE_DEVICES') != '' or any(
        k.startswith('BOPL') or k in ('PYTHONPATH','PYTHONHOME','LD_PRELOAD','LD_LIBRARY_PATH','LD_AUDIT')
        for k in os.environ):
    raise RuntimeError('need clean CPU environment and -B')
sys.path.insert(0, str(HERE.parent/'mature_duel'))
from duel import c, f, Clock, layout, np

BR = c.ART/'br01'
OUT = c.ART/'qm01'
PILOT = c.ART/'qm01-smoke'
TRAIN = '4aaac81fea8735c45cddc4225aa5a4e1f1f00272a10dddb3d0bcba6218fc5bee'
CLOSURE = '2278608c3112ef4d9105fa8120e5529b06892ac3dd993947c4aea74c5fd1a163'
ENDPOINTS = 'd013c70273bd0d828cbc7c46d39dd38d32e9f42843301a6f6aa0914873460806'
D0 = '0f441dd12d23bbf7711eb5e351f0c15ab261f36b764543b0a37f73430aea60a8'
ENV = {k:v for k,v in os.environ.items() if k.startswith('BOPL')}
WARNING = re.compile(rb'Bopl policy observation overflow: (\d+) entities, (\d+) slimes, (\d+) slots \(truncated\)')


def guard():
    assert Path(sys.prefix) == c.ART/'venv' and Path.cwd() == c.ROOT
    assert os.sched_getaffinity(0) == {9} and os.nice(0) == 19 and len(os.listdir('/proc/self/task')) == 1
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['PYTHONNOUSERSITE'] == '1'
    assert all(os.environ[k+'_NUM_THREADS'] == '1' for k in ('OPENBLAS','OMP','MKL','RAYON','NUMEXPR'))
    assert ENV == {k:v for k,v in os.environ.items() if k.startswith('BOPL')}
    assert ENV['BOPL_RL_FORM_BODY'] == ENV['BOPL_RL_ABILITY_SPAWNS'] == '0' and ENV['BOPL_RL_NO_RECORD'] == '1'
    for path in [c.ROOT, c.ROOT/'train', HERE.parent, HERE, OUT, PILOT, c.ART, BR,
                 *(c.ART/k for k in ('horizon01','teacher_screen01','defense01','response01','single01',
                                     'mirror01','mirror01/panel','mature_duel01','fm01','fm01-canary'))]:
        assert not (path/'PAUSE').exists(), 'paused: '+str(path)
    assert shutil.disk_usage(c.ART).free > 28*2**30
    assert int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0]) > 4*2**20


def sealed(path, expected):
    data = path.read_bytes()
    assert not path.is_symlink() and sha256(data).hexdigest() == expected, path
    return json.loads(data)


def model(seed):
    return BR/f'broad_{seed}/train/checkpoints/policy-491520000.bin'


def freeze():
    assert tuple(f.ALL) == d.IDS and (layout.V4_ENTITIES,layout.V4_SLIMES,layout.V4_SLOTS) == (48,32,24)
    pins = sealed(f.HERE/'pins.json','cf87a39225c0b04eac1f94fdd2fbfa329ce42a8b77474ead47c913520e9362fc')
    pins = {k:v for k,v in pins.items() if 'v5_h512_s2/' not in k and not k.endswith('.md')}
    for name, digest in pins.items():
        assert c.digest(c.ROOT/name) == digest, name
    for path in [HERE/'README.md', HERE/'design.py', HERE/'run.py', HERE.parent/'mature_duel/duel.py',
                 c.ROOT/'eval/telemetry.py', c.ROOT/'eval/evaluation_protocol.py']:
        pins[str(path.relative_to(c.ROOT))] = c.digest(path)
    records = sealed(BR/'complete.json', CLOSURE)['records']
    actors = sealed(HERE.parent/'br_oracle/endpoints.json', ENDPOINTS)
    actors['base'] = [c.digest(c.MODEL), c.digest(c.SIDECAR)]
    assert set(records) == {f'broad_{s}' for s in d.SEEDS} and set(actors) == {'base', *map(str,d.SEEDS)}
    assert len({pair[0] for pair in actors.values()}) == 7
    for seed in d.SEEDS:
        name = f'broad_{seed}'
        job = sealed(BR/name/'receipt.json', records[name])
        path = model(seed)
        weight, metadata = actors[str(seed)]
        assert job['seed'] == seed and job['pin'] == TRAIN and job['path'] == str(path)
        assert job['endpoint'] == dict(sha256=weight, metadata_sha256=metadata)
        assert not path.is_symlink() and c.digest(path) == weight
        meta = sealed(Path(str(path)+'.json'), metadata)
        cfg = meta['config']
        env, load = cfg['native']['env'], cfg['loadouts']
        assert meta['weights_sha256'] == weight and cfg['init_weights'] == dict(zip(('sha256','metadata_sha256'),actors['base']))
        assert (meta['architecture'],meta['precision'],meta['obs_size'],meta['action_sizes']) == (layout.V4_ARCHITECTURE,'float32',4836,[256,16,5])
        assert (meta['hidden'],meta['num_layers'],meta['aim_ar'],meta['aim_fourier']) == (512,1,1,4)
        assert meta['learner_steps'] == job['learner_steps'] == 245760000 and meta['step'] == job['physical_steps'] == 491520000
        assert cfg.get('weights','raw') == 'raw' and cfg['seed'] == env['seed'] == seed
        assert cfg['v4_shape'] == meta['v4_shape'] and cfg['v4_shape']['ablate'] == 112
        assert layout.action_flags(cfg) == layout.action_flags(env) == 0
        assert cfg['learner_delay_ticks'] == cfg['observation_delay_ticks'] == env['learner_delay'] == 0
        assert [env[k] for k in ('players','slots','mode','stocks','warmup_ticks','action_repeat','max_episode_ticks','observation_delay')] == [2,3,0,0,240,4,d.LIMIT,9]
        assert load['mode'] == 'set' and load['learner_first'] is True and len(load['lineups']) == 256
        table = ''.join(','.join(map(str,row))+'\n' for row in load['lineups']).encode()
        assert sha256(table).hexdigest() == job['outputs']['lineups.txt'] == c.digest(BR/name/'lineups.txt')
    return dict(protocol='QM01', inputs=pins, actors=actors, base_d0_metadata=D0, closure=CLOSURE,
                schedule=d.checksum(d.schedule()), smoke=d.checksum(d.schedule(True)), environment=ENV,
                python=sys.version, numpy=np.__version__)


@contextmanager
def capture():
    # C fprintf(stderr), not Python sys.stderr. Single thread; restore even on a failed game.
    sys.stderr.flush()
    with TemporaryFile() as buf:
        original = os.dup(2)
        try:
            os.dup2(buf.fileno(), 2)
            result = []
            yield result
        finally:
            sys.stderr.flush()
            os.dup2(original, 2)
            os.close(original)
            buf.seek(0)
            data = buf.read()
            if sys.exc_info()[0] is not None:
                os.write(2, data)
            else:
                result.extend(warnings(data))


def warnings(data):
    counts = []
    for line in data.splitlines():
        match = WARNING.fullmatch(line)
        assert match, f'unexpected shim diagnostic: {line[:256]!r}'
        counts.append(list(map(int,match.groups())))
    assert len(counts) <= 2
    return counts


def observe(obs, tick, events):
    if obs[5] or obs[7]:
        dropped = [round(float(obs[i])*n) for i,n in ((5,48),(7,32))]
        assert any(dropped) and all(0 <= v <= n and abs(float(obs[i])*n-v)<1e-4
                                    for v,i,n in zip(dropped,(5,7),(48,32)))
        events.append([tick,*dropped])


def identities(row, actors, self_test=False):
    keys = ['base' if self_test else str(row['seed']), 'base']
    return [actors[keys[i ^ row['seat']]][0] for i in (0,1)]


def play(row, specs, actors, self_test=False):
    guard()
    trace, sd, events = sha256(), None, [[],[]]
    ids = identities(row, actors, self_test)
    with capture() as lines, ExitStack() as stack:
        world = f.world(stack,row,row['seat'],False)
        assert Path(world.game).resolve() == c.SIMS['q32'].resolve()
        clocks = [Clock(f.agent(stack,specs[key],row,i)) for i,key in enumerate(ids)]
        assert all(x.a.player == i and x.a.id == 'policy:'+ids[i] for i,x in enumerate(clocks))
        for e in range(d.LIMIT+1):
            state = world.state
            h = state.header
            assert h.episode_ticks == e and h.tick == 240+e and h.player_count == 2 and not h.flags & 8
            wire = c.state_bytes(state)
            trace.update(wire)
            if h.entity_count:
                entity = type(state.entities[0])
                flags = np.ndarray((h.entity_count,),dtype='<u4',buffer=wire,
                          offset=C.sizeof(h)+2*C.sizeof(state.players[0])+entity.flags.offset,
                          strides=(C.sizeof(entity),))
                assert not int(np.bitwise_or.reduce(flags)) & (3 << 24)
            if sd is None and h.sudden_death:
                sd = e
            if h.flags & 1:
                assert e and all(x.a.decisions == (e+3)//4 for x in clocks)
                game = dict(ticks=e,sd_tick=sd,timeout=bool(h.flags&2),
                            won=[bool(p.flags&2) for p in state.players[:2]],trace=trace.hexdigest())
                break
            assert e < d.LIMIT and not h.flags & 2
            packets = [x.tick(wire,e) for x in clocks]
            for x, packet, history in zip(clocks,packets,events,strict=True):
                trace.update(struct.pack('<BH',*packet))
                if e % 4 == 0:
                    observe(x.a.observation,e,history)
            world.step(packets)
    game.update(overflow_lines=len(lines),max_first_overflow=max((x[0] for x in lines),default=None))
    return dict(row=row,actors=ids,game=game,events=events,warnings=lines)


def check_games(rows, records, actors, self_test=False):
    assert type(records) is list and len(records) == len(rows)
    for i, (row, r) in enumerate(zip(rows,records,strict=True)):
        assert set(r) == {'row','actors','game','events','warnings'} and d._same(r['row'],row)
        assert d._same(r['actors'],identities(row,actors,self_test))
        g, lines, events = r['game'], r['warnings'], r['events']
        d._validate(g,i)
        assert type(lines) is list and g['overflow_lines'] == len(lines) <= 2
        for counts in lines:
            assert type(counts) is list and len(counts) == 3 and all(type(v) is int and v >= 0 for v in counts)
            assert any(v > limit for v,limit in zip(counts,(48,32,24)))
        assert g['max_first_overflow'] == max((x[0] for x in lines),default=None)
        assert type(events) is list and len(events) == 2
        for history in events:
            assert type(history) is list and (not history or lines)
            prev = -4
            for event in history:
                assert type(event) is list and len(event) == 3 and all(type(v) is int for v in event)
                tick, entities, slimes = event
                assert prev < tick < g['ticks'] and tick % 4 == 0 and 0 <= entities <= 48 and 0 <= slimes <= 32 and entities+slimes
                prev = tick
    return [r['game'] for r in records]


def reservation(spec, invocation, smoke):
    assert re.fullmatch('[0-9a-f]{32}',invocation)
    return dict(spec=spec,pin=d.checksum(spec),invocation=invocation,smoke_sha256=smoke)


def receipt(plan, pilot, controls, records=None):
    actors, rows = plan['spec']['actors'], d.schedule(True)
    check_games(rows,pilot,actors)
    check_games(rows[:2],controls,actors,True)
    a,b = controls
    assert d._same(a,dict(b,row=a['row']))
    assert sum(d.half_points(x['row'],x['game']) for x in controls) == 2
    result = dict(plan=plan,pilot=pilot,controls=controls)
    assert (records is None) == (plan['smoke_sha256'] is None)
    if records is not None:
        rows = d.schedule()
        games = check_games(rows,records,actors)
        result.update(records=records,summary=d.summarize(rows,games))
    return result


def verify(folder, spec, digest, smoke=None, prior=None):
    assert (smoke is None) == (prior is None) and folder == (PILOT if prior is None else OUT)
    if prior is not None:
        assert d.checksum(prior) == smoke
    obj = sealed(folder/'receipt.json',digest)
    plan = reservation(spec,obj['plan']['invocation'],smoke)
    assert (folder/'plan.json').read_bytes() == d.canonical(plan)
    if prior is not None:
        assert prior['plan']['invocation'] != plan['invocation']
        assert all(d._same(prior[k],obj[k]) for k in ('pilot','controls'))
    expected = receipt(plan,obj['pilot'],obj['controls'],obj.get('records'))
    assert d.checksum(expected) == digest
    return expected


def publish(path, record):
    with NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(d.canonical(record))
        tmp.flush()
        os.fsync(tmp.fileno())
        guard()
        os.link(tmp.name,path)


def launch(spec, smoke, prior):
    assert (smoke is None) == (prior is None)
    if prior is not None:
        assert d.checksum(prior) == smoke
    folder = PILOT if prior is None else OUT
    plan = reservation(spec,os.environ['INVOCATION_ID'],smoke)
    assert not OUT.exists() and (prior is None or prior['plan']['invocation'] != plan['invocation'])
    with Path(__file__).open('rb') as lock, TemporaryDirectory() as tmp:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        base, digest = f.zero(c.MODEL,Path(tmp))
        actors = spec['actors']
        specs = {actors[str(s)][0]:(model(s),actors[str(s)][0]) for s in d.SEEDS}
        specs[digest] = base,digest
        def unchanged():
            guard()
            assert freeze() == spec and c.digest(base) == digest and c.digest(Path(str(base)+'.json')) == D0
            if prior is not None:
                verify(PILOT,spec,smoke)
        unchanged()
        folder.mkdir()
        publish(folder/'plan.json',plan)
        rows = d.schedule(True)
        pilot = [play(row,specs,actors) for row in rows]
        if prior is None:
            assert d._same(pilot,[play(row,specs,actors) for row in rows])
        controls = [play(row,specs,actors,True) for row in rows[:2]]
        records = None
        if prior is not None:
            assert d._same(prior['pilot'],pilot) and d._same(prior['controls'],controls)
            unchanged()
            records = []
            for i,row in enumerate(d.schedule(),1):
                records.append(play(row,specs,actors))
                if i%48 == 0:
                    print(f'QM01 {i}/{d.N} CPU {time.process_time():.1f}s',flush=True)
        result = receipt(plan,pilot,controls,records)
        unchanged()
        assert (folder/'plan.json').read_bytes() == d.canonical(plan)
        publish(folder/'receipt.json',result)
        print(folder/'receipt.json',flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    ap.add_argument('mode',choices=('check','smoke','verify-smoke','run','verify'))
    ap.add_argument('--pin')
    ap.add_argument('--smoke-sha256')
    ap.add_argument('--receipt-sha256')
    args = ap.parse_args()
    mode, smoke = args.mode,args.smoke_sha256
    assert (smoke is not None) == (mode not in ('check','smoke'))
    assert (args.receipt_sha256 is not None) == (mode == 'verify')
    cpu,wall = {'run':(28800,57600),'smoke':(600,1200)}.get(mode,(120,240))
    resource.setrlimit(resource.RLIMIT_CPU,(cpu,cpu))
    signal.alarm(wall)
    guard()
    spec = freeze()
    if mode == 'check':
        assert not args.pin or args.pin == d.checksum(spec)
        print(d.checksum(spec))
        return
    assert args.pin == d.checksum(spec), 'pin missing or drifted'
    prior = verify(PILOT,spec,smoke) if smoke is not None else None
    if mode == 'verify-smoke':
        print('verified smoke',smoke)
    elif mode == 'verify':
        print(json.dumps(verify(OUT,spec,args.receipt_sha256,smoke,prior)['summary'],indent=2))
    else:
        launch(spec,smoke,prior)


if __name__ == '__main__':
    main()
