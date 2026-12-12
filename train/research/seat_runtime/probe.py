"""Synthetic seat, control and policy-clock checks in private Linux Unity launches. No real players, rendering, GPU or deployment."""
from pathlib import Path
import argparse
import json
import re
import sys
import os
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GAME = ROOT / 'game'
ART = ROOT / 'native/artifacts/rl'
MODEL = ART / 'renew_ab/direct_12401/checkpoints/policy-032768000.bin'
sys.dont_write_bytecode = True
sys.path[:0] = [str(ROOT / 'Tools'), str(ROOT / 'eval'), str(ROOT)]
os.environ.update(OPENBLAS_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='', BOPL_RL_BACKEND='rust', BOPL_RL_FORM_BODY='1')
from play_vs_agent_results import seat_verified, kit_verified, parse_kit, sha256
from replay_data import ReplayWorld, decode


def patch(src, dst, pairs):
    text = src.read_text()
    for old, new in pairs:
        if text.count(old) != 1:
            raise ValueError(f'Source changed: {src} / {old}')
        text = text.replace(old, new)
    dst.write_text(text)


def build(tmp, frames=False, cadence=False, *, adapt_sources=None):
    linux = tmp / 'Linux'
    subprocess.run(['cp', '-aL', '--reflink=auto', GAME / 'Builds/Linux', linux], check=True)
    managed = linux / 'BoplBattle_Data/Managed'
    plugins = linux / 'BoplBattle_Data/Plugins/x86_64'
    sdk = subprocess.check_output(['dotnet', '--list-sdks'], text=True).splitlines()[-1]
    version, path = sdk.split(' [')
    compiler = Path(path.rstrip(']')) / version / 'Roslyn/bincore/csc.dll'
    refs = ['-r:' + str(p) for p in managed.glob('*.dll') if p.name != 'Assembly-CSharp.dll']
    sources = list((GAME / 'Assets/Scripts/Assembly-CSharp').rglob('*.cs')) + list((ROOT / 'bridge').glob('*.cs'))
    for name, pairs in {
        'PerfHud.cs': [('instance = gameObject.AddComponent<PerfHud>();', 'instance = gameObject.AddComponent<PerfHud>(); SeatProbe.Start();'),
                       ('float unscaledDeltaTime = Time.unscaledDeltaTime;', 'SeatProbe.Frame(); float unscaledDeltaTime = Time.unscaledDeltaTime;')],
        'CharacterSelectHandler.cs': [('LoadPreviousChoices();', '''LoadPreviousChoices();
            characterSelectBoxes[0].playerInit = SeatProbe.Human();
            characterSelectBoxes[0].menuState = CharSelectMenu.ready;
            startButtonAvailable = allReadyForMoreThanOneFrame = true;
            TryStartGame_inner(); return;''')],
        'Updater.cs': [('RlAgent.AfterTick();', 'RlAgent.AfterTick(); SeatProbe.Tick();'),
                       ('uint tickCount = (uint)Environment.TickCount;', 'uint tickCount = 25117179;')],
    }.items():
        src, = (p for p in sources if p.name == name)
        patch(src, tmp / name, pairs)
        sources[sources.index(src)] = tmp / name
    probe = HERE / 'SeatProbe.cs'
    if frames:
        # Defer normal quit by two Update calls so terminal frame time is known.
        # Also allow an intentional warmup abort in one isolated launch.
        patch(probe, tmp / 'SeatProbe.cs', [
            ('static int ticks;', 'static int ticks, resultFrames;'),
            ('if (File.Exists(result))', 'if (File.Exists(result) && ++resultFrames >= 3)'),
            ('++ticks;', '++ticks; if (ticks == 215 && Environment.GetEnvironmentVariable("PROBE_ABORT") == "1") Application.Quit();')])
        probe = tmp / 'SeatProbe.cs'
        if cadence:
            # Virtual clock only. After the scripted human input has settled,
            # force periods with zero, two and six simulation ticks per frame.
            patch(probe, probe, [('++ticks;', '''++ticks;
            if (ticks == 300) Time.captureFramerate = 120;
            if (ticks == 450) Time.captureFramerate = 30;
            if (ticks == 600) Time.captureFramerate = 10;
            if (ticks == 720) Time.captureFramerate = 60;
            Debug.Log($"CADENCE tick={ticks} frame={Time.frameCount}");''')])
    extras = [probe] if adapt_sources is None else adapt_sources(tmp, sources)
    subprocess.run(['dotnet', compiler, '-noconfig', '-nostdlib+', '-target:library', '-unsafe+',
                    '-langversion:9.0', '-warn:0', '-out:' + str(managed / 'Assembly-CSharp.dll'),
                    *refs, *sources, *extras], cwd=tmp, check=True, stdout=sys.stderr)
    # Compile a private instrumented copy of the native shim and trainer headers.
    (tmp / 'train').mkdir()
    for pattern in ('*.h', '*.c'):
        for src in (ROOT / 'train').glob(pattern):
            shutil.copy2(src, tmp / 'train')
    shutil.copy2(ROOT / 'Makefile', tmp)
    shutil.copytree(ROOT / 'sim/abi', tmp / 'sim/abi')
    h = tmp / 'train/bopl_puffer.h'
    sig = 'static void bopl_encode_one(BoplPuffer *env, const BoplRlState *state, int a, int count_overflow, Bopl4Shared *shared) {'
    patch(h, h, [(sig, 'static unsigned probe_tick[BOPL_MAX_PLAYERS];\n' + sig + '\n    probe_tick[a]=state?state->header.episode_ticks:~0u;')])
    c = tmp / 'train/bopl_agent.c'
    line = '*out=a->phase.actions[a->player];'
    patch(c, c, [(line, line + r'''
    static FILE *trace;
    if (!trace) trace=fopen(getenv("PROBE_TRACE"), "w");
    fprintf(trace, "%u %d %d %u %u %u\n", e,a->player,a->decisions,probe_tick[a->player],out->angle,out->buttons);''')])
    puff, = (ART / 'dependencies').glob('Puff*/src')
    subprocess.run(['make', '-s', '-j1', f'OUT={tmp}/bin', f'PUFFERLIB={puff}', 'agent'], cwd=tmp, check=True, stdout=sys.stderr)
    shutil.copy2(tmp / 'bin/libbopl_agent.so', plugins)
    shutil.copy2(ROOT / 'native/target-q32/release/libbopl_sim.so', plugins / 'libbopl_sim_q32.so')


def run(tmp, model, seat, device, control, kit, frames=False, abort=False):
    linux = tmp / 'Linux'
    plugins = linux / 'BoplBattle_Data/Plugins/x86_64'
    d = tmp / f'{seat}-{device}-{int(control)}'
    if abort:
        d = tmp / 'abort'
    d.mkdir(mode=0o700)
    policy = d / 'policy.bin'
    shutil.copy2(model, policy)
    side = model.with_suffix('.bin.json')
    conf = json.loads(side.read_text())
    assert sha256(policy) == conf['weights_sha256']
    if control:
        conf['config'].update(learner_delay_ticks=9, observation_delay_ticks=9)
        policy.with_suffix('.bin.json').write_text(json.dumps(conf))
    else:
        shutil.copy2(side, policy.with_suffix('.bin.json'))
    env = dict(PATH=os.environ['PATH'], HOME=str(d), XDG_CONFIG_HOME=str(d), TMPDIR=str(d),
               CUDA_VISIBLE_DEVICES='', LIBGL_ALWAYS_SOFTWARE='1', LD_LIBRARY_PATH=str(plugins),
               XDG_RUNTIME_DIR=str(d), PROBE_DEVICE=device, BOPL_AGENT=str(policy), BOPL_AGENT_SEED='1234', BOPL_AGENT_SEAT=str(seat),
               BOPL_AGENT_SHADOW='1', BOPL_AGENT_RESULTS=str(d / 'results.jsonl'), BOPL_DEMOLOG='1',
               PROBE_TRACE=str(d / 'trace'))
    if frames:
        env['BOPL_AGENT_FRAMES'] = '1'
    if abort:
        env['PROBE_ABORT'] = '1'
    if kit:
        env['BOPL_AGENT_KIT'] = kit
    with (d / 'stdout').open('w') as out:
        subprocess.run(['timeout', '-k', '3', '150', './BoplBattle.x86_64', '-batchmode', '-nographics', '-noaudio',
                        '-job-worker-count', '1', '-logFile', str(d / 'Player.log')],
                       env=env, cwd=linux, stdout=out, stderr=subprocess.STDOUT, check=True)


def verify(tmp, model, sim, seat, device, control, kit):
    d = tmp / f'{seat}-{device}-{int(control)}'
    g = json.loads((d / 'results.jsonl').read_text())
    log = (d / 'Player.log').read_text()
    delay = 9 if control else 0
    b = seat - 1
    n = g['episode_ticks']
    policy = d / 'policy.bin'
    metadata = json.loads(model.with_suffix('.bin.json').read_text())
    if control:
        metadata['config'].update(learner_delay_ticks=9, observation_delay_ticks=9)
    assert metadata == json.loads((d / 'policy.bin.json').read_text())
    assert sha256(policy) == metadata['weights_sha256'] and g['agent_id'] == 'policy:' + sha256(policy)
    assert seat_verified(g, str(seat)) and g['duel_match'] == 1
    assert g['game_ended'] and not g['failed'] and not g['ability_spawns'] and g['search'] is None
    assert g['hitstop_clock'] == 'frozen' and g['seed'] == g['base_seed'] == 1234
    assert g['shadow'] == 'ended' and g['shadow_compared'] == n + 1
    agent, = g['agents']
    assert not agent['failed'] and agent['player'] == seat and agent['index'] == b
    assert agent['team'] == g['players'][b]['team']
    assert kit_verified(g, kit) if kit else agent['kit'] == [2, 4, 14]
    assert agent['policy_clock'] == {'observation_delay_ticks': delay, 'repeat': 4}
    assert agent['decisions'] == g['decisions'] == g['timing']['bridge_decision_ticks'] == (n + 3) // 4
    spawns = re.findall(r'^SPAWNLOG P(\d+) team (\d+) spawn#(\d+) at \(([^,]+),([^)]+)\)', log, re.M)
    assert [s[:3] for s in spawns] == [('1', '1', '0'), ('2', '5', '1')]
    assert float(spawns[0][3]) < 0 < float(spawns[1][3])
    events = re.findall(r'^PROBE tick=(\d+) P(\d+) bound=True raw=\d+,(\w+) edge=(\w+)', log, re.M)
    assert events == [(tick, str(3-seat), down, edge) for tick, down, edge in
                      [('215', 'True', 'False'), ('241', 'True', 'True'), ('280', 'False', 'False')]]
    m, inputs = decode(g['replay'])
    assert m['source'] == g['source_hash'] and m['catalog'] == g['catalog_hash']
    assert (m['level'], m['mode'], m['stocks'], m['seed']) == (g['level'], g['game_mode'], g['stocks'], 25117179) == (0, 0, 0, 25117179)
    assert len(m['players']) == 2 and m['ticks'] == g['level_ticks'] == n + 240 and g['warmup_ticks'] == 240
    for i, (player, replay) in enumerate(zip(g['players'], m['players'])):
        assert all(player[k] == replay[k] for k in ('id', 'team', 'keyboard', 'abilities'))
        assert player['team'] == (1, 5)[i] and player['keyboard'] == (i != b and device == 'keyboard')
        assert player['abilities'] == (agent['kit'] if i == b else [4, 14, 2]) and replay['color'] == int(i == b)
    assert not inputs['delay'].any() and not inputs['buttons'][:240].any() and not inputs['angle'][:240].any()
    human = inputs[240:, 1-b]
    if device == 'keyboard':
        assert (human['buttons'][:20] == 513).all() and (human['buttons'][20:] == 128).all()
    else:
        for key, start, end in [('buttons', 1, 0), ('angle', 1, 128)]:
            assert (human[key][:20] == start).all() and (human[key][20:] == end).all()
    rows = [tuple(map(int, line.split())) for line in (d / 'trace').read_text().splitlines()]
    assert len(rows) == n
    for e, row in enumerate(rows):
        act = inputs[e+240, b]
        origin = e // 4 * 4
        assert row == (e, b, e//4 + 1, max(0, origin-delay), int(act['angle']), int(act['buttons'])), (d, e, row)
        assert row[4:] == rows[origin][4:] and (row[5] & 14).bit_count() <= 1
    # The Rust port reports placeholder identity fields. Run one tick past the
    # recording's horizon so a truncation cannot masquerade as natural death.
    with ReplayWorld(m, '/dev/null', limit=m['ticks']+1, game=sim, check_identity=False) as w:
        for tick, action in enumerate(inputs, 1):
            w.step(list(zip(action['angle'], action['buttons'])))
            if w.ended:
                break
        state = w.state
        assert w.ended and tick == m['ticks'] and not state.header.flags & (2|8)
        assert all(bool(p.flags & 2) == q['won_round'] for p, q in zip(state.players, g['players']))
    return dict(bot_seat=seat, synthetic_device=device, delay_ticks=delay, first_encoder_ticks=[r[3] for r in rows[:20:4]],
                packets=n, decisions=g['decisions'], shadow_compared=g['shadow_compared'], endpoint_match=True,
                spawn=int(spawns[b][2]), bot_xy=list(map(float, spawns[b][3:])), trace_sha256=sha256(d / 'trace'), replay_sha256=m['sha256'])


def main():
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kit', type=parse_kit, help='exercise a no-picker kit override')
    parser.add_argument('--verify', type=Path, metavar='DIR', help='recheck a trusted previous run (loads its q32 library)')
    parser.add_argument('--model', type=Path, default=MODEL, help='zero-delay single-slot renewable .bin with .bin.json')
    parser.add_argument('--frames', action='store_true', help='verify the optional frame journal and a warmup abort')
    args = parser.parse_args()
    if args.frames:
        sys.path.insert(0, str(HERE.parent / 'frame_ledger'))
        from verify_frames import verify_probe
    os.nice(max(0, 15 - os.nice(0)))
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-2:])
    model = args.model.resolve()
    side = model.with_suffix('.bin.json')
    meta = json.loads(side.read_text())
    assert sha256(model) == meta['weights_sha256']
    config = meta['config']
    assert config['observation_delay_ticks'] == config['learner_delay_ticks'] == 0
    assert config['renewable_hold'] == config['single_slot_only'] == 1
    tmp = args.verify.resolve() if args.verify else Path(tempfile.mkdtemp(prefix='seat-runtime-', dir='/tmp'))
    print(tmp, file=sys.stderr, flush=True)
    if not args.verify:
        build(tmp, args.frames)
    data = tmp / 'Linux/BoplBattle_Data'
    plugins = data / 'Plugins/x86_64'
    sim = plugins / 'libbopl_sim_q32.so'
    legs = [(seat, device, False) for device in ('keyboard', 'pad') for seat in (1, 2)] + [(2, 'pad', True)]
    results = []
    for leg in legs:
        if not args.verify:
            run(tmp, model, *leg, args.kit, args.frames)
        row = verify(tmp, model, sim, *leg, args.kit)
        if args.kit:
            row['kit_request'] = args.kit
        if args.frames:
            row['frames'] = verify_probe(tmp / f'{leg[0]}-{leg[1]}-{int(leg[2])}')
        results.append(row)
    if args.frames:
        if not args.verify:
            run(tmp, model, 1, 'keyboard', False, args.kit, frames=True, abort=True)
        verify_probe(tmp / 'abort', abort=True)
    print(json.dumps(dict(synthetic=True, world_seed=25117179, sampler_seed=1234, map=0, warmup_ticks=240, repeat=4,
                          weights_sha256=sha256(model), sidecar_sha256=sha256(side), sim_sha256=sha256(sim),
                          instrumented_shim_sha256=sha256(plugins / 'libbopl_agent.so'),
                          instrumented_assembly_sha256=sha256(data / 'Managed/Assembly-CSharp.dll'), legs=results), indent=2))


if __name__ == '__main__':
    main()
