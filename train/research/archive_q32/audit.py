"""Replay the fixed archive on pinned Linux Rust libraries; no policies or Unity."""
from collections import Counter, defaultdict
from contextlib import contextmanager
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT / 'native/artifacts/rl'
ARCH = ART / 'human_reps/mac_human'
JOURNAL = ARCH / 'games.jsonl'
RULES = ARCH / 'excluded.json'
RESEARCH = ART / 'libbopl_research.so'
TRAIN = ART / 'libbopl_sim.so'
Q32 = ROOT / 'native/target-q32/release/libbopl_sim.so'
SOURCES = {'d0562ac89d03d46f24f122a08f4f5366c675cc94a015a4ccaf7adc124af089b7': 'old',
           '830b5767ec129ed9781a2d8d7bdeda3d3c114b3e23d3d72a059a71cf8e79e461': 'new'}
CATALOG = 'ce6e268b47f035a03a001ca5bb4720d375aa5020e4e8372aad43e67f8e480c19'
PINS = {Q32: '4a955ebe9fa1cf50a8dbc12112f7c4b82e35dcf65cad092246c4ed89094f34da',
        TRAIN: '26d86e6a698d32fd6a5f290c3e21257ba121bac2acff5c59c3be02ddf084614a',
        RESEARCH: '99e617f3b087b9ab799a067ec72c57987c2e758b7e4505824603e9b7a4dd0a00',
        JOURNAL: 'c55f22707eb7ffb41682f2d5eb39bfc4c72af3f1468349c64a52a7854092320e',
        RULES: 'e39b76f5366023c56871d4c2672820ed48553cb544327f76e78444313248ad15'}
WARMUP, LIMIT = 240, 2160000


def guard():
    assert os.sched_getaffinity(0) == {7} and os.nice(0) == 19
    assert len(os.listdir('/proc/self/task')) == 1 and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(os.environ[key+'_NUM_THREADS'] == '1' for key in ('OPENBLAS', 'OMP', 'MKL', 'RAYON', 'NUMEXPR'))
    for folder in (ROOT, HERE, HERE.parent, ART, ARCH, ARCH.parent, ART/'human', ART/'human/20261211-204153',
                   *(ART/k for k in ('horizon01', 'teacher_screen01', 'defense01', 'response01', 'single01',
                                     'mirror01', 'mirror01/panel', 'mature_duel01', 'tactical01', 'archive_q32'))):
        assert not (folder/'PAUSE').exists(), f'paused: {folder}'
    assert time.process_time() < 380


def hashes():
    paths = [*PINS, HERE/'audit.py', HERE/'run.sh', ROOT/'eval/replay_data.py', ROOT/'eval/environment.py',
             ROOT/'native/fixtures/movement.rep']
    h = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    assert all(h[p] == v for p, v in PINS.items())
    fp, = Q32.parent.rglob('lib-bopl_sim.json')
    assert set(json.loads(json.loads(fp.read_text())['features'])) == {'default', 'q32'}
    return {str(p.relative_to(ROOT)): v for p, v in h.items()}


if not __debug__:
    raise RuntimeError('Assertions required')
resource.setrlimit(resource.RLIMIT_CPU, (385, 385))
guard()
assert not any(k.startswith('BOPL_') for k in os.environ)
INITIAL = hashes()
os.environ.update(BOPL_RL_BACKEND='rust', BOPL_RL_FORM_BODY='0', BOPL_RL_NO_RECORD='1',
                  BOPL_RL_ABILITY_SPAWNS='0', BOPL_RESEARCH_LIBRARY=str(RESEARCH))
sys.path[:0] = [str(ROOT/'eval'), str(ROOT)]
from replay_data import LIB, ReplayWorld, decode, action_array


def select(games, rules, counts):
    seen = set()
    for g in games:
        counts['journal'] += 1
        if len(g['players']) != 2:
            counts['not_duel'] += 1
        elif g['failed']:
            counts['failed'] += 1
        elif any(e['session'] == g['session'] and ('rounds' not in e or g['round'] in e['rounds']) for e in rules):
            counts['excluded'] += 1
        elif g['replay_sha256'] in seen:
            counts['duplicate'] += 1
        else:
            seen.add(g['replay_sha256'])
            counts['eligible'] += 1
            yield g


def validate(g, m, x):
    assert m['sha256'] == g['replay_sha256']
    assert m['source'] == g['source_hash'] and m['source'] in SOURCES
    assert m['catalog'] == g['catalog_hash'] == CATALOG
    assert (m['level'], m['mode'], m['stocks']) == (g['map'], g['game_mode'], g['stocks'])
    assert len(m['players']) == len(g['players']) == 2 and not g['failed']
    assert g['warmup_ticks'] == WARMUP and 0 < g['ticks'] < LIMIT
    assert len(x) == m['ticks'] == g['level_ticks'] == g['ticks'] + WARMUP
    assert not x['delay'].any() and not x['angle'][:WARMUP].any() and not x['buttons'][:WARMUP].any()
    assert g['agent_index'] == 1 and g['agent_player'] == 2 and g['side'] == 0
    for i, (p, q) in enumerate(zip(g['players'], m['players'])):
        assert all(p[k] == q[k] for k in ('id', 'team', 'abilities', 'keyboard'))
        assert p['agent'] is (i == 1) and p['won_round'] is (g['outcome'] == 'ab'[i])
    assert g['outcome'] in ('a', 'b') and m['players'][0]['team'] != m['players'][1]['team']


def check_identity(api, handle):
    # Archive labels were verified independently above. Neither Rust build
    # attests a Unity build; this is NOT the live shadow admission path.
    assert (api.bopl_rl_source_hash(handle), api.bopl_rl_catalog_hash(handle)) == (b'c0debab5'*8, b'ca7a109f'*8)


@contextmanager
def direct(api, config, form):
    # Invoke the same Rust ABI directly to avoid private library copies on disk.
    h = api.bopl_rl_open(None, None, None, 60000, None, 0)
    assert h
    try:
        check_identity(api, h)
        os.environ['BOPL_RL_FORM_BODY'] = str(form)
        assert api.bopl_rl_reset(h, C.byref(config)) == 0, api.bopl_rl_error(h)
        os.environ['BOPL_RL_FORM_BODY'] = '0'
        yield api, h
    finally:
        os.environ['BOPL_RL_FORM_BODY'] = '0'
        api.bopl_rl_close(h)


def backend(path):
    api = C.CDLL(str(path))
    assert api.bopl_rl_abi_version() == 3
    for key in ('open', 'reset', 'step', 'state', 'error', 'close', 'source_hash', 'catalog_hash'):
        name = 'bopl_rl_' + key
        fn, src = getattr(api, name), getattr(LIB, name)
        fn.argtypes, fn.restype = src.argtypes, None if key == 'close' else src.restype
    return api


def endpoint(tick, n, flags, wins, target):
    assert 0 <= tick <= n and not flags & (2 | 8), 'failed or truncated'
    if not flags & 1:
        assert tick == n
        return 'open'
    if tick < n:
        return 'early'
    return 'exact' if wins == target else 'wrong_winner'


def compare(first, a, b, tick):
    if 'one_unit' not in first:
        delta = max(abs(getattr(a[i], f)-getattr(b[i], f)) for i in range(2) for f in ('x', 'y'))
        if delta:
            first.setdefault('xy', tick)
        if delta >= (1 << 32):
            first['one_unit'] = tick
    if 'deaths' not in first and any(a[i].deaths != b[i].deaths for i in range(2)):
        first['deaths'] = tick


def clear_initial_jump(x):
    # Post hoc sensitivity, not a repair: held-button state may matter too.
    modified = x.copy()
    for row in modified[WARMUP:]:
        if not row['buttons'][0] & 1:
            break
        row['buttons'][0] = int(row['buttons'][0]) ^ 1
    return modified


def jump_sensitivity(q32, config, x, target, n):
    with direct(q32, config, 0) as (api, h):
        for tick, row in enumerate(clear_initial_jump(x)[WARMUP:], 1):
            if tick % 512 == 0:
                guard()
            actions = action_array(list(zip(row['angle'], row['buttons'])))
            assert api.bopl_rl_step(h, actions, 2, 1) == 0, api.bopl_rl_error(h)
            state = api.bopl_rl_state(h).contents
            assert state.header.episode_ticks == tick and not state.header.flags & (2 | 8)
            if state.header.flags & 1 or tick == n:
                wins = tuple(bool(state.players[i].flags & 2) for i in range(2))
                return endpoint(tick, n, state.header.flags, wins, target), tick, wins
    raise AssertionError('incomplete diagnostic')


def simulate(g, m, x, q32, train, fresh_q32, fresh_train):
    target = tuple(p['won_round'] for p in g['players'])
    n = g['ticks']
    finished, first, stamped = {}, {'pinned': {}, 'fresh': {}}, False
    with ReplayWorld(m, '/dev/null', limit=LIMIT, game=TRAIN, warmup_ticks=WARMUP, check_identity=False) as w, \
            direct(q32, w.config, 0) as q, direct(train, w.config, 1) as form, \
            direct(fresh_q32, w.config, 0) as fq, direct(fresh_train, w.config, 0) as ft:
        check_identity(LIB, w.handle)
        active = {'train': (LIB, w.handle), 'q32': q, 'form': form, 'fresh_q32': fq, 'fresh_train': ft}
        for tick in range(n+1):
            if tick and tick % 512 == 0:
                guard()
            if tick:
                row = x[WARMUP + tick - 1]
                actions = action_array(list(zip(row['angle'], row['buttons'])))
                for api, h in active.values():
                    assert api.bopl_rl_step(h, actions, 2, 1) == 0, api.bopl_rl_error(h)
            states = {k: api.bopl_rl_state(h).contents for k, (api, h) in active.items()}
            for k, s in states.items():
                header = s.header
                assert header.player_count == 2 and header.warmup_ticks == WARMUP
                assert header.episode_ticks == tick and not header.flags & (2 | 8)
                if k == 'form' and not stamped:
                    stamped = any(s.entities[i].flags & (1 << 25) for i in range(header.entity_count))
                if header.flags & 1 or tick == n:
                    wins = tuple(bool(s.players[i].flags & 2) for i in range(2))
                    kind = endpoint(tick, n, header.flags, wins, target)
                    finished[k] = (kind, tick, wins)
                    del active[k]
            for prefix, label in (('', 'pinned'), ('fresh_', 'fresh')):
                left, right = prefix+'train', prefix+'q32'
                if left in active and right in active:
                    compare(first[label], states[left].players, states[right].players, tick)
            if not active:
                break
    assert len(finished) == 5
    altered = jump_sensitivity(fresh_q32, w.config, x, target, n) if x['buttons'][WARMUP, 0] & 1 else None
    return finished, first, stamped, altered


def main():
    counts = Counter()
    games = list(select(map(json.loads, JOURNAL.read_text().splitlines()), json.loads(RULES.read_text()), counts))
    assert len(games) == 371
    # build imports audit for the same startup guards.
    sys.modules.setdefault('audit', sys.modules[__name__])
    from build import OUT, source_digest, sha
    receipt = json.loads((OUT/'receipt.json').read_text())
    def verify_control():
        assert receipt['source_sha256'] == source_digest() and receipt['script_sha256'] == sha(HERE/'build.py')
        for k in ('q32', 'f64'):
            assert receipt[k] == sha(OUT/(k+'.so'))
    verify_control()
    libs = [backend(p) for p in (Q32, TRAIN, OUT/'q32.so', OUT/'f64.so')]
    assert len({api._handle for api in libs}) == len(libs)
    session_rounds = Counter()
    bridge = Counter()
    by_session = defaultdict(Counter)
    groups = defaultdict(Counter)
    identities, outcomes = hashlib.sha256(), hashlib.sha256()
    for i, g in enumerate(games):
        guard()
        path = ARCH / Path(g['replay']).name
        m, x = decode(path)
        validate(g, m, x)
        identities.update(bytes.fromhex(m['sha256']))
        ends, first, stamped, altered = simulate(g, m, x, *libs)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == m['sha256']
        outcomes.update((json.dumps([m['sha256'], ends, first, stamped, altered], sort_keys=True)+'\n').encode())
        session_rounds[g['session'], g['round']] += 1
        start = 'jump' if x['buttons'][WARMUP, 0] & 1 else 'no_jump'
        bridge[start+'_'+ends['fresh_q32'][0]] += 1
        if altered is not None:
            bridge['sensitivity_'+ends['fresh_q32'][0]+'_'+altered[0]] += 1
        t, q = (ends[k][0] for k in ('train', 'q32'))
        ft, fq = (ends[k][0] for k in ('fresh_train', 'fresh_q32'))
        by_session[g['session']]['q32_only'] += fq == 'exact' and ft != 'exact'
        by_session[g['session']]['train_only'] += ft == 'exact' and fq != 'exact'
        by_session[g['session']]['residual'] += fq != 'exact'
        pair = ('both_exact' if q == 'exact' else 'train_only') if t == 'exact' else (
               'q32_only' if q == 'exact' else 'neither')
        for key in ('all', SOURCES[m['source']] + '_stocks_' + str(m['stocks']), pair):
            c = groups[key]
            c['games'] += 1
            c['active_ticks'] += g['ticks']
            c['pair_' + t + '_' + q] += 1
            c['form_endpoint_changed'] += ends['form'] != ends['train']
            c['form_stamp_seen'] += stamped
            c['fresh_pair_' + ft + '_' + fq] += 1
            for k in ('train', 'q32'):
                c[k+'_fresh_endpoint_changed'] += ends['fresh_'+k] != ends[k]
            for label, ticks in first.items():
                for k in ('xy', 'one_unit', 'deaths'):
                    c[label+'_preterminal_' + k] += k in ticks
            for k in ('train', 'q32'):
                c[k+'_'+ends[k][0]] += 1
                if ends[k][0] == 'early':
                    c[k+'_early_by_one_tick'] += ends[k][1] == g['ticks'] - 1
        if (i+1) % 50 == 0:
            print(f'{i+1} archives processed, {time.process_time():.1f} CPU seconds', file=sys.stderr)
    verify_control()
    assert hashes() == INITIAL
    guard()
    print(json.dumps(dict(sha256=INITIAL, ordered_replays_sha256=identities.hexdigest(),
                          ordered_results_sha256=outcomes.hexdigest(), selection=counts, groups=groups,
                          sources=SOURCES, catalog=CATALOG, sessions=len({g['session'] for g in games}),
                          maps=len({g['map'] for g in games}), warmup=WARMUP, cap=LIMIT,
                          python=sys.version, fresh_build=receipt, fresh_p1_first_active_packet=bridge,
                          session_round_multiplicity=Counter(session_rounds.values()),
                          fresh_sessions_with={k:sum(c[k] > 0 for c in by_session.values())
                                               for k in ('q32_only', 'train_only', 'residual')}), sort_keys=True, indent=2))
    print(f'{time.process_time():.1f} CPU seconds', file=sys.stderr)


if __name__ == '__main__':
    main()
