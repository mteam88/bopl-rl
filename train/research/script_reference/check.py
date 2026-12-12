"""Factual P2 script recovery only. Both seats advance on recorded inputs."""
from collections import Counter, defaultdict
from contextlib import contextmanager
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT / 'native/artifacts/rl'
ARCH = ART / 'human_reps/mac_human'
JOURNAL, RULES = ARCH/'games.jsonl', ARCH/'excluded.json'
Q32 = ROOT/'native/target-q32/release/libbopl_sim.so'
RESEARCH, SHIM = ART/'libbopl_research.so', ART/'libbopl_agent.so'
PINS = {
    JOURNAL: 'c55f22707eb7ffb41682f2d5eb39bfc4c72af3f1468349c64a52a7854092320e',
    RULES: 'e39b76f5366023c56871d4c2672820ed48553cb544327f76e78444313248ad15',
    Q32: '4a955ebe9fa1cf50a8dbc12112f7c4b82e35dcf65cad092246c4ed89094f34da',
    RESEARCH: '99e617f3b087b9ab799a067ec72c57987c2e758b7e4505824603e9b7a4dd0a00',
    SHIM: '6b1d6499329076f170b04b7665f24565de08c2e8b04ae8870fab94db23f0b61e',
}
GAME = '6c4cec9a90f92dc4238bcfb228fc5484294bc49eca85c3675c3b0d9e7ba70ffa'
SOURCE = 'd0562ac89d03d46f24f122a08f4f5366c675cc94a015a4ccaf7adc124af089b7'
CATALOG = 'ce6e268b47f035a03a001ca5bb4720d375aa5020e4e8372aad43e67f8e480c19'
FAMILIES = {
    'a7a0d82feca79db79b901e01af610cc4dd7461e1aef2080adbf9560849c67975':
        {'mixed-v2-hard': 26, 'evasive-v2-hard': 15},
    'dd8cfb95089bd3f94bc2eeb04a29775dfd600c8e965c5553c17f774c41aefe8b':
        {'pursuer-hard': 9, 'archer-hard': 7, 'mixed-hard': 4, 'evasive-hard': 4},
}
KITS = [[4, 14, 2], [2, 4, 14]]
WARMUP, REPEAT, LIMIT = 240, 4, 2160000


def guard():
    assert os.sched_getaffinity(0) == {5} and os.nice(0) == 19
    assert len(os.listdir('/proc/self/task')) == 1 and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert all(os.environ[k+'_NUM_THREADS'] == '1' for k in ('OMP','OPENBLAS','MKL','RAYON','NUMEXPR'))
    assert shutil.disk_usage(ART).free > 20 * 2**30
    for folder in (ROOT, HERE.parent, HERE, ART, ARCH.parent, ARCH, ART/'human', ART/'human/20261211-204153',
                   *(ART/k for k in ('horizon01','teacher_screen01','defense01','response01','single01',
                                     'mirror01','mirror01/panel','mature_duel01','tactical01','archive_q32',
                                     'script_reference'))):
        assert not (folder/'PAUSE').exists(), f'paused: {folder}'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    paths = [*PINS, HERE/'check.py', HERE/'test_check.py', HERE/'run.sh', ROOT/'native/tools/reference.py',
             *(ROOT/'eval'/p for p in ('agent_shim.py','environment.py','replay_data.py','layout.py',
                                        'telemetry.py','evaluation_protocol.py'))]
    result = {p: sha(p) for p in paths}
    for p, digest in PINS.items():
        assert result[p] == digest, p
    return {str(p.relative_to(ROOT)): v for p, v in result.items()}


if not __debug__:
    raise RuntimeError('Assertions required')
resource.setrlimit(resource.RLIMIT_CPU, (180, 180))
guard()
assert not any(k.startswith('BOPL_') for k in os.environ)
INITIAL = hashes()
os.environ.update(BOPL_RL_BACKEND='rust', BOPL_RL_FORM_BODY='0', BOPL_RL_ABILITY_SPAWNS='0',
                  BOPL_RL_NO_RECORD='1', BOPL_RESEARCH_LIBRARY=str(RESEARCH), BOPL_AGENT_LIBRARY=str(SHIM))
sys.path[:0] = [str(ROOT/'eval'), str(ROOT)]
from agent_shim import Agent, state_bytes
from replay_data import LIB, Config, PlayerConfig, action_array, decode

# Use the Rust ABI directly (no temporary shared-library copies or game launch).
api = C.CDLL(str(Q32))
assert api.bopl_rl_abi_version() == 3
for key in ('open','reset','state','step','error','close','source_hash','catalog_hash'):
    name = 'bopl_rl_' + key
    fn, src = getattr(api, name), getattr(LIB, name)
    fn.argtypes, fn.restype = src.argtypes, None if key == 'close' else src.restype


def select(counts):
    rules = json.loads(RULES.read_text())
    seen = set()
    for g in map(json.loads, JOURNAL.read_text().splitlines()):
        counts['journal'] += 1
        if len(g['players']) != 2:
            counts['non_duel'] += 1
        elif g['failed']:
            counts['failed'] += 1
        elif any(e['session'] == g['session'] and ('rounds' not in e or g['round'] in e['rounds']) for e in rules):
            counts['excluded'] += 1
        elif g['replay_sha256'] in seen:
            counts['duplicate'] += 1
        else:
            seen.add(g['replay_sha256'])
            counts['eligible'] += 1
            if not g['b'].startswith('bot:'):
                counts['non_script'] += 1
            elif g['stocks'] != 0:
                counts['other_stocks'] += 1
            else:
                counts['selected'] += 1
                yield g


def load(g):
    path = ARCH / Path(g['replay']).name
    m, x = decode(path)
    assert m['sha256'] == g['replay_sha256'] and g['game_sha256'] == GAME
    assert m['source'] == g['source_hash'] == SOURCE and m['catalog'] == g['catalog_hash'] == CATALOG
    assert (m['level'], m['mode'], m['stocks']) == (g['map'], g['game_mode'], g['stocks']) == (g['map'], 0, 0)
    assert len(m['players']) == len(g['players']) == 2 and not g['failed']
    assert g['agent_index'] == 1 and g['agent_player'] == 2 and g['side'] == 0 and g['outcome'] in ('a','b')
    assert g['agent'] in FAMILIES[g['library_sha256']] and g['b'] == 'bot:' + g['agent']
    assert g['agent_sha256'] is None and 0 <= g['seed'] < 2**32
    assert g['warmup_ticks'] == WARMUP and 0 < g['ticks'] < LIMIT - WARMUP
    assert len(x) == m['ticks'] == g['level_ticks'] == g['ticks'] + WARMUP
    assert g['decisions'] == (g['ticks'] + REPEAT - 1) // REPEAT
    assert not x['delay'].any() and not x['angle'][:WARMUP].any() and not x['buttons'][:WARMUP].any()
    for i, (p, q) in enumerate(zip(g['players'], m['players'])):
        assert all(p[k] == q[k] for k in ('id','team','keyboard','abilities'))
        assert p['agent'] is (i == 1) and p['won_round'] is (g['outcome'] == 'ab'[i])
        assert not p['keyboard'] and p['abilities'] == KITS[i]
    assert m['players'][0]['team'] != m['players'][1]['team']
    for field in ('angle','buttons'):
        p2 = x[field][WARMUP:,1]
        assert (p2 == p2[::REPEAT].repeat(REPEAT)[:len(p2)]).all()
    return m, x


@contextmanager
def world(m, warmup=WARMUP):
    cfg = Config(m['seed'], m['level'], 2, 3, m['stocks'], m['mode'], warmup, LIMIT)
    for i, p in enumerate(m['players']):
        cfg.player[i] = PlayerConfig(p['color'], p['team'], p['keyboard'], (C.c_uint32*3)(*p['abilities']))
    h = api.bopl_rl_open(None, None, None, 60000, None, 0)
    assert h
    try:
        assert (api.bopl_rl_source_hash(h), api.bopl_rl_catalog_hash(h)) == (b'c0debab5'*8, b'ca7a109f'*8)
        assert api.bopl_rl_reset(h, C.byref(cfg)) == 0, api.bopl_rl_error(h)
        yield h, cfg
    finally:
        api.bopl_rl_close(h)


def step(h, row):
    actions = action_array(list(zip(row['angle'], row['buttons'])))
    assert api.bopl_rl_step(h, actions, 2, 1) == 0, api.bopl_rl_error(h)


def state(h, tick, warmup=WARMUP):
    s = api.bopl_rl_state(h).contents
    hdr = s.header
    assert hdr.tick == warmup + tick and hdr.episode_ticks == tick and hdr.warmup_ticks == warmup
    assert hdr.player_count == 2 and not hdr.flags & (2 | 8)
    return s


def explicit_start(m, x):
    # Independent reset path: play the recorded neutral prefix from level tick zero.
    with world(m, 0) as (h, _):
        for e, row in enumerate(x[:WARMUP]):
            assert not state(h, e, 0).header.flags & 1
            step(h, row)
        s = state(h, WARMUP, 0)
        assert not s.header.flags & 1
        # Change only the two clock-origin fields in a private copy.
        copy = type(s).from_buffer_copy(s)
        copy.header.episode_ticks = 0
        copy.header.warmup_ticks = WARMUP
        return state_bytes(copy)


def reset_agent(a, g, m):
    a.lib.bopl_agent_set_map.argtypes = [C.c_void_p, C.c_uint32]
    a.lib.bopl_agent_set_map.restype = None
    a.lib.bopl_agent_set_map(a.handle, m['level'])
    a.reset(g['seed'])  # not the replay world seed
    assert not a.is_policy and a.id == g['b'] and a.decisions == 0
    assert a.abilities == KITS[1] and a.warmup_ticks == WARMUP and a.lib.bopl_agent_repeat(a.handle) == REPEAT
    assert a.observation_delay == 9  # network buffer only; script receives current state


def factual(h, a, g, x):
    result = Counter(games=1, expected_ticks=g['ticks'], expected_decisions=g['decisions'])
    trace = hashlib.sha256()
    first = None
    for e, row in enumerate(x[WARMUP:]):
        if not e % 512:
            guard()
        s = state(h, e)
        if s.header.flags & 1:
            break
        wire = state_bytes(s)
        status, pred = a.tick(wire)
        assert status == 0 and a.decisions == e // REPEAT + 1
        target = int(row['angle'][1]), int(row['buttons'][1])
        trace.update(wire)
        trace.update(bytes([pred[0]]) + pred[1].to_bytes(2, 'little'))
        result['ticks'] += 1
        result['wrong_ticks'] += pred != target
        if e % REPEAT == 0:
            held = pred
            result['decisions'] += 1
            result['wrong_decisions'] += pred != target
            result['wrong_angle'] += pred[0] != target[0]
            result['wrong_buttons'] += pred[1] != target[1]
            if first is None and pred != target:
                first = e
        assert pred == held
        step(h, row)  # never use generated packets, including after a mismatch
    n = result['ticks']
    s = state(h, n)
    trace.update(state_bytes(s))
    if s.header.flags & 1:
        assert a.tick(s)[0] == 1 and a.decisions == result['decisions']
        correct = all(bool(p.flags & 2) == q['won_round'] for p, q in zip(s.players, g['players']))
        endpoint = 'early' if n < g['ticks'] else ('exact' if correct else 'wrong_winner')
    else:
        assert n == g['ticks']
        endpoint = 'open'
    result['end_' + endpoint] += 1
    result['missing_ticks'] = g['ticks'] - n
    result['missing_decisions'] = g['decisions'] - result['decisions']
    result['packet_exact_games'] = int(n == g['ticks'] and not result['wrong_ticks'])
    result['joint_exact_games'] = int(result['packet_exact_games'] and endpoint == 'exact')
    return result, first, trace.hexdigest()


def audit(g, m, x):
    with world(m) as (h, cfg), Agent(g['agent'], players=2, player=1) as a:
        initial = state(h, 0)
        assert not initial.header.flags & 1 and initial.header.slime_count == 2
        assert [(p.id, p.team) for p in initial.players[:2]] == [(p['id'], p['team']) for p in m['players']]
        assert {p.owner: list(p.abilities) for p in initial.slimes[:2]} == {1: KITS[0], 2: KITS[1]}
        start = state_bytes(initial)
        neutral_exact = start == explicit_start(m, x)
        reset_agent(a, g, m)
        first = factual(h, a, g, x)
        # Repeat on the same handles, including policy reset after terminal.
        assert api.bopl_rl_reset(h, C.byref(cfg)) == 0, api.bopl_rl_error(h)
        assert state_bytes(state(h, 0)) == start
        reset_agent(a, g, m)
        assert factual(h, a, g, x) == first, g['replay_sha256']
        result, miss, digest = first
        result['neutral_reset_exact'] = int(neutral_exact)
        result['repeat_trace_exact'] = 1
        result['full_check_exact'] = result['joint_exact_games'] * int(neutral_exact)
        return result, miss, digest


def main():
    counts = Counter(failed=0, duplicate=0)
    games = list(select(counts))
    assert len(games) == 65 and counts['eligible'] == 371
    assert Counter((g['library_sha256'], g['agent']) for g in games) == {
        (rev, name): n for rev, names in FAMILIES.items() for name, n in names.items()}
    groups = defaultdict(Counter)
    identities, ledger = hashlib.sha256(), hashlib.sha256()
    seeds = set()
    failures = []
    for g in games:
        guard()
        m, x = load(g)
        result, miss, trace = audit(g, m, x)
        assert sha(Path(m['path'])) == m['sha256']
        identities.update(bytes.fromhex(m['sha256']))
        seeds.add(m['seed'])
        rev = g['library_sha256'][:8]
        for k in ['all', rev, rev + '/' + g['agent']]:
            groups[k].update(result)
        ledger.update((json.dumps([m['sha256'], result, miss, trace], sort_keys=True)+'\n').encode())
        if not result['full_check_exact']:
            failures.append(dict(sha256=m['sha256'], family=g['agent'], first_miss=miss, **result))
    guard()
    assert hashes() == INITIAL
    report = dict(hashes=INITIAL, selection=counts, historical=dict(game=GAME, source=SOURCE, catalog=CATALOG,
                  scripts=FAMILIES, ordered_kits=KITS), replay_id_digest=identities.hexdigest(),
                  trace_ledger_digest=ledger.hexdigest(), groups=groups, failures=failures,
                  distinct=dict(maps=len({g['map'] for g in games}), world_seeds=len(seeds),
                                script_seeds=len({g['seed'] for g in games}), sessions=len({g['session'] for g in games})))
    print(json.dumps(report, sort_keys=True, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    if sys.argv[1:] == ["--test"]:
        sys.modules["check"] = sys.modules[__name__]
        import test_check, unittest
        unittest.main(module=test_check, argv=[sys.argv[0]])
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit("Usage: run.sh [--test]")
