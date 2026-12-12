"""Independent Linux native backend differential; NOT a shadow admission mechanism."""
import ctypes as C
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

if not __debug__:
    raise RuntimeError('Integrity assertions require non-optimized Python')
assert len(os.sched_getaffinity(0)) == 1 and os.nice(0) >= 15
assert not any(k.startswith('BOPL_') for k in os.environ), 'Use a clean BOPL environment'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT / 'native/artifacts/rl'
JOURNAL = ART / 'human/20261211-204153/games.jsonl'
RESEARCH = ART / 'libbopl_research.so'
RUNTIME = HERE.parent / 'mac_runtime'
GATE = RUNTIME / 'shadow_gate.json'
SOURCE = '830b5767ec129ed9781a2d8d7bdeda3d3c114b3e23d3d72a059a71cf8e79e461'
CATALOG = 'ce6e268b47f035a03a001ca5bb4720d375aa5020e4e8372aad43e67f8e480c19'
PLACEHOLDERS = (b'c0debab5'*8, b'ca7a109f'*8)
TMP = Path(sys.argv[1]).resolve()
REF = TMP / 'oracle/BoplSimNative.so'
RUST = TMP / 'q32/release/libbopl_sim.so'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


assert sha(RESEARCH) == '99e617f3b087b9ab799a067ec72c57987c2e758b7e4505824603e9b7a4dd0a00'
assert sha(JOURNAL) == '4ac0337455d3d89047ef8c4bde3044c89212d0ae3b8898dd1fc7260d8258ac93'
assert sha(GATE) == '239fcebd66c3fa61fee8bcc8242fd1ea914aa5264c62376aeb474216be9ae91a'
assert (ROOT / 'game/Assets/Resources/SimulationReference.txt').read_text().strip() == SOURCE
fingerprint, = RUST.parent.rglob('lib-bopl_sim.json')
assert set(json.loads(json.loads(fingerprint.read_text())['features'])) == {'default', 'q32'}
assert REF.is_file() and RUST.is_file() and not REF.samefile(RUST)
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  DOTNET_PROCESSOR_COUNT='1', OPENBLAS_NUM_THREADS='1', RAYON_NUM_THREADS='1',
                  BOPL_SIM_EXPORT=str(ROOT), BOPL_RESEARCH_LIBRARY=str(RESEARCH),
                  BOPL_RL_FORM_BODY='0', BOPL_RL_NO_RECORD='0', BOPL_RL_ABILITY_SPAWNS='0')
sys.path[:0] = [str(ROOT/'eval'), str(ROOT)]
from replay_data import LIB, ReplayWorld, action_array, decode
from agent_shim import state_bytes


def check_gate():
    # Separate process: clock.py has its own environment. Change only the test
    # library path, not any admission rule. Check the old fixture too.
    saved = json.loads(GATE.read_text())
    assert sha(RUNTIME/'shadow_gate.py') == saved['probe']
    assert sha(ART/'libbopl_agent.so') == saved['agent']
    code = '''import json, os, shadow_gate as g, sys
os.environ['BOPL_RL_FORM_BODY'] = '0'
if sys.argv[1]: g.SIMS['q32'] = g.Path(sys.argv[1])
print(json.dumps(g.inspect()))'''
    for candidate in ('', str(RUST)):
        output = subprocess.check_output([sys.executable, '-B', '-c', code, candidate], cwd=RUNTIME)
        assert json.loads(output) == {**saved, 'q32': sha(RUST) if candidate else saved['q32']}
    return saved['cases'][SOURCE]['replays']


@contextmanager
def candidate_world(config):
    # This ABI backend only receives reset config and angle/button actions.
    # It never receives the human archive or represents itself as its origin.
    err = C.create_string_buffer(1024)
    world = LIB.bopl_rl_open(os.fsencode(RUST), os.fsencode(ROOT/'native/fixtures/movement.rep'),
                             b'/dev/null', 60000, err, len(err))
    if not world:
        raise RuntimeError(err.value.decode())
    try:
        assert (LIB.bopl_rl_source_hash(world), LIB.bopl_rl_catalog_hash(world)) == PLACEHOLDERS
        if LIB.bopl_rl_reset(world, C.byref(config)):
            raise RuntimeError(LIB.bopl_rl_error(world).decode())
        yield world
    finally:
        LIB.bopl_rl_close(world)


def trial(game, replays, negative=False):
    path = JOURNAL.parent / Path(game['replay']).name
    m, inputs = decode(path)  # authentic BOPLREP2 + checksum
    assert m['sha256'] == replays[path.name] == game['replay_sha256']
    assert (m['source'], m['catalog']) == (game['source_hash'], game['catalog_hash']) == (SOURCE, CATALOG)
    assert (m['level'], m['stocks'], m['mode']) == (game['map'], game['stocks'], game['game_mode'])
    n, warmup = game['ticks'], game['warmup_ticks']
    assert warmup == 240 and m['ticks'] == n + warmup == game['level_ticks']
    assert not inputs[:warmup]['angle'].any() and not inputs[:warmup]['buttons'].any()
    assert len(m['players']) == len(game['players']) == 2 and not game['failed']
    for i, (p, q) in enumerate(zip(game['players'], m['players'])):
        assert all(p[k] == q[k] for k in ('id', 'team', 'abilities', 'keyboard'))
        assert p['agent'] == (i == game['agent_index']) and p['won_round'] == (p['team'] == game['winner_team'])
    assert m['players'][0]['team'] != m['players'][1]['team']
    digest, size, creators = hashlib.sha256(), 0, 0
    with ReplayWorld(m, '/dev/null', limit=2160000, game=REF, warmup_ticks=warmup) as ref, \
            candidate_world(ref.config) as sim:
        for tick in range(n+1):
            a, b = ref.state, LIB.bopl_rl_state(sim).contents
            left, right = state_bytes(a), state_bytes(b)
            if left != right:
                at = next((i for i, (u,v) in enumerate(zip(left,right)) if u != v), min(len(left),len(right)))
                if negative and tick > 0:
                    return dict(round=game['round'], first_difference=tick, wire_byte=at)
                raise AssertionError((game['round'], tick, at, len(left), len(right)))
            assert a.header.player_count == 2 and a.header.warmup_ticks == warmup
            assert a.header.episode_ticks == tick and ref.ended == (tick == n) and not a.header.flags & (2|8)
            creators += any((a.entities[i].flags >> 16) & 255 for i in range(a.header.entity_count))
            digest.update(left)
            size += len(left)
            if tick == n:
                assert all(bool(p.flags & 2) == q['won_round'] for p,q in zip(a.players,game['players']))
                break
            row = inputs[warmup + tick]
            act = list(zip(row['angle'],row['buttons']))
            ref.step(act)
            other = action_array(act)
            if negative and tick == 0:
                other[0].buttons ^= 1  # isolated candidate only: flip jump for one tick
            if LIB.bopl_rl_step(sim, other, 2, 1):
                raise RuntimeError(LIB.bopl_rl_error(sim).decode())
    assert not negative, 'negative control was undetected'
    return dict(round=game['round'], map=m['level'], state_pairs=n+1, bytes_per_stream=size,
                creator_states=creators, wire_sha256=digest.hexdigest())


def main():
    paths = [REF, RUST, RESEARCH, JOURNAL, GATE, Path(__file__), ROOT/'eval/replay_data.py',
             ROOT/'eval/agent_shim.py', ROOT/'eval/environment.py', ROOT/'native/fixtures/movement.rep']
    hashes = {p.name:sha(p) for p in paths}
    replays = check_gate()
    games = list(map(json.loads, JOURNAL.read_text().splitlines()))
    assert len(games) == len(replays) == len({Path(g['replay']).name for g in games}) == 14
    rounds = [trial(g, replays) for g in games]
    summary = {k:sum(r[k] for r in rounds) for k in ('state_pairs','bytes_per_stream','creator_states')}
    assert summary['state_pairs'] == 16557
    report = dict(sha256=hashes, source=SOURCE, catalog=CATALOG, default_gate_reproduced_both_builds=True,
                  negative_control=trial(games[0], replays, True), rounds=rounds, totals=summary,
                  maps=sorted({g['map'] for g in games}), bot_indices=sorted({g['agent_index'] for g in games}),
                  initial_abilities=sorted({a for g in games for p in g['players'] for a in p['abilities']}))
    assert hashes == {p.name:sha(p) for p in paths}
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
