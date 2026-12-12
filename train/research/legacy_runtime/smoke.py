"""Legacy 142B EMA at zero delay through the bridge, in private offline headless Linux launches.

Development wiring smoke with one synthetic keyboard per leg. No gameplay or strength claim,
no real player, rendering, GPU, Steam, network or installed file. Originals are only read.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'Tools'))
from play_vs_agent_results import fixed_policy_verified, freeze_launch, kit_verified, seat_verified, sha256

LEGACY = ROOT / 'native/artifacts/rl/v5_h512_142b/v5-142b-ema.bin'
WEIGHTS_SHA = 'b6b0a6a1cec4583362f06882bb050e659df44fb906c8c564279be111e09c2e1e'
SIDECAR_SHA = 'e91f1a1152d2cdce13b6c0950aeaf4fc1465be657d8cffef100521318ac5009f'
# The shadow build the D0 dummy's probe recorded (../seat_runtime/report.json).
Q32 = ROOT / 'native/target-q32/release/libbopl_sim.so'
Q32_SHA = '4a955ebe9fa1cf50a8dbc12112f7c4b82e35dcf65cad092246c4ed89094f34da'
ARCHIVER = ROOT / 'Tools/play_vs_agent_results.py'
CLOCKS = ('learner_delay_ticks', 'observation_delay_ticks')
KIT = '16,28,14'  # Roll, Beam, Platform
SEED, WORLD_SEED, WARMUP, REPEAT, LIMIT = 1234, 25117179, 240, 4, 10800
HOLD_LENGTHS = (1, 2, 4, 8, 16)  # train/bopl_layout.h; the legacy hold head latches buttons
CPU, WALL, LEG_WALL, IDLE = 5, 700, 240, 0.15
PAUSES = (ROOT, ROOT / 'train', HERE.parent, HERE, HERE.parent / 'seat_runtime', ROOT / 'native/artifacts/rl')
# Appended to the dummy probe's own shim trace patch; its trace format is untouched.
LATCH_C = r'''
    static FILE *latch;
    if (!latch) latch=fopen(getenv("PROBE_LATCH"), "w");
    fprintf(latch, "%u %d %d %d %d %d\n", e,a->decision[0],a->decision[1],a->decision[2],a->phase.fresh[a->player],env->hold_left[a->player]);'''


def require(ok, why):
    if not ok:
        raise ValueError(why)


# ---- provenance: the private sidecar ----

def derive_sidecar(original):
    """The pinned sidecar with config's two clocks 9 -> 0: two bytes differ, nothing is reserialised."""
    require(hashlib.sha256(original).hexdigest() == SIDECAR_SHA, 'not the pinned legacy sidecar')
    expected = json.loads(original)
    derived = original
    for key in CLOCKS:
        require(type(expected['config'][key]) is int and expected['config'][key] == 9, f'{key} is not 9')
        old = f'"{key}": 9,'.encode()
        require(original.count(f'"{key}"'.encode()) == original.count(old) == 1, f'{key} is not unique')
        derived = derived.replace(old, f'"{key}": 0,'.encode())
        expected['config'][key] = 0
    changed = [i for i, (a, b) in enumerate(zip(original, derived)) if a != b]
    require(len(derived) == len(original) and len(changed) == 2 and json.loads(derived) == expected
            and all(original[i:i+1] == b'9' and derived[i:i+1] == b'0' for i in changed), 'more than two clocks changed')
    return derived


def shim_int(text, key):
    """bopl_agent.c's sidecar reader: the first quoted key before a colon decides, wherever it is nested."""
    found = re.search(r'"%s"[ \t\n\r]*:' % re.escape(key), text)
    value = found and re.match(r'\s*[+-]?\d+', text[found.end():])
    return int(value.group()) if value else None


def shim_view(sidecar):
    """What the unmodified shim takes from a sidecar. A reading aid: the launch's policy_clock is the evidence."""
    text = sidecar.decode()
    def read(key, default):
        value = shim_int(text, key)
        return default if value is None else value
    limit = shim_int(text, 'max_episode_ticks')
    return dict(delay=0 if shim_int(text, 'learner_delay_ticks') == 0 else read('observation_delay_ticks', 9),
                repeat=read('action_repeat', 4), warmup=read('warmup_ticks', 240),
                limit=read('episode_ticks', 7200) if limit is None else limit,
                kit=[read(f'ability{slot}', default) for slot, default in ((1, 2), (2, 4), (3, 14))],
                action_flags=[key for key in ('single_slot_only', 'no_idle_hold', 'renewable_hold') if shim_int(text, key)])


def stage_model(tmp):
    """Private copies: unmodified weights beside the derived sidecar, plus the original for the negative control."""
    side = Path(str(LEGACY) + '.json')
    original = side.read_bytes()
    derived = derive_sidecar(original)
    view = shim_view(derived)
    require(view == dict(delay=0, repeat=REPEAT, warmup=WARMUP, limit=LIMIT, kit=[2, 4, 14], action_flags=[]),
            f'unexpected shim reading {view}')
    require(shim_view(original) == dict(view, delay=9), 'original sidecar is not the nine-tick twin')
    model = tmp / 'model'
    model.mkdir(mode=0o700)
    shutil.copyfile(LEGACY, model / 'policy.bin')
    (model / 'policy.bin.json').write_bytes(derived)
    (model / 'original.bin.json').write_bytes(original)
    require(sha256(model / 'policy.bin') == WEIGHTS_SHA, 'not the pinned legacy weights')
    nested = json.loads(derived)['config']['native']['env']
    provenance = dict(weights=str(LEGACY), weights_sha256=WEIGHTS_SHA, original_sidecar=str(side),
                      original_sidecar_sha256=SIDECAR_SHA, derived_sidecar_sha256=sha256(model / 'policy.bin.json'),
                      changed={f'config.{key}': [9, 0] for key in CLOCKS}, bytes_changed=2,
                      untouched_training_record={k: nested[k] for k in ('observation_delay', 'learner_delay')},
                      shim_reading=view)
    (model / 'provenance.json').write_text(json.dumps(provenance, indent=2, sort_keys=True) + '\n')
    return provenance


# ---- the production fixed-launch check, unmodified ----

def launch_args(game, library, shadow, agent, seat, out, results):
    return argparse.Namespace(game=game, library=library, shadow_library=shadow, results=results, roster_log=None,
                              player_log=None, out=out, catalog=None, agent=str(agent), seat=str(seat), kit=KIT, frames=False)


def fixed_launch_static(tmp, game, library, shadow):
    """Both seats must pass production's SHA, kit-pool and integer D0 checks; the original sidecar must fail them."""
    model = tmp / 'model'
    scratch = Path(tempfile.mkdtemp(prefix='fixed-launch-', dir=tmp))
    manifests = {}
    for seat in (1, 2):
        freeze_launch(launch_args(game, library, shadow, model / 'policy.bin', seat, scratch, scratch / 'results'),
                      scratch / str(seat), str(seat))
        manifest = json.loads((scratch / str(seat)).read_text())
        files = manifest['files']
        require(files['model']['sha256'] == WEIGHTS_SHA and files['sidecar']['sha256'] == sha256(model / 'policy.bin.json')
                and (manifest['seat'], manifest['kit'], manifest['agent']) == (str(seat), KIT, str(model / 'policy.bin')),
                'fixed launch froze other inputs')
        manifests[str(seat)] = {key: entry['sha256'] for key, entry in files.items()}
    control = scratch / 'original'
    control.mkdir()
    shutil.copyfile(model / 'policy.bin', control / 'policy.bin')
    shutil.copyfile(model / 'original.bin.json', control / 'policy.bin.json')
    try:
        freeze_launch(launch_args(game, library, shadow, control / 'policy.bin', 1, control, control / 'results'),
                      control / 'manifest', '1')
    except ValueError as error:
        refusal = str(error)
    else:
        raise ValueError('production accepted the nine-tick sidecar')
    require(refusal == 'fixed duel requires explicit learner_delay_ticks=0', f'unexpected refusal: {refusal}')
    shutil.rmtree(scratch)
    return dict(accepted=manifests, original_sidecar_refused=refusal)


# ---- host safety ----

def cpu_busy(seconds, cpu=CPU):
    def sample():
        fields = next(f for f in map(str.split, Path('/proc/stat').read_text().splitlines()) if f[0] == f'cpu{cpu}')
        values = list(map(int, fields[1:9]))
        return sum(values) - values[3] - values[4], sum(values)
    busy, total = sample()
    time.sleep(seconds)
    after, total_after = sample()
    return (after - busy) / max(1, total_after - total)


def host_state(idle_seconds):
    available = int(re.search(r'^MemAvailable:\s+(\d+) kB', Path('/proc/meminfo').read_text(), re.M).group(1)) * 1024
    return dict(affinity=sorted(os.sched_getaffinity(0)), nice=os.nice(0), cuda=os.environ.get('CUDA_VISIBLE_DEVICES'),
                paused=[str(p) for p in PAUSES if (p / 'PAUSE').exists()], disk_free=shutil.disk_usage('/tmp').free,
                ram_available=available, cpu_busy=round(cpu_busy(idle_seconds), 3))


def blockers(state):
    found = []
    if state['affinity'] != [CPU] or state['nice'] != 19:
        found.append(f'requires taskset -c {CPU} nice -n 19')
    if state['cuda'] != '':
        found.append('requires CUDA_VISIBLE_DEVICES empty')
    found += ['paused: ' + p for p in state['paused']]
    if state['disk_free'] <= 28 * 2**30:
        found.append('free disk not above 28 GiB')
    if state['ram_available'] <= 5 * 2**30:
        found.append('available RAM not above 5 GiB')
    if state['cpu_busy'] > IDLE:
        found.append(f"CPU {CPU} not idle: {state['cpu_busy']:.0%} busy")
    return found


def guard(idle_seconds):
    state = host_state(idle_seconds)
    found = blockers(state)
    require(not found, 'launch blocked: ' + '; '.join(found))
    return state


# ---- private build and launch ----

_seat = None


def seat_probe():
    """../seat_runtime/probe.py, the D0 dummy's probe, loaded unmodified as the build and replay helper."""
    global _seat
    if _seat is None:
        spec = importlib.util.spec_from_file_location('seat_probe', HERE.parent / 'seat_runtime/probe.py')
        _seat = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_seat)
    return _seat


def build(tmp):
    """The dummy probe's instrumented private player, plus one additive log of the shim's latch state."""
    seat = seat_probe()
    require(sha256(Q32) == Q32_SHA, 'unexpected q32 shadow build')
    original, applied = seat.patch, []
    def patch(src, dst, pairs):
        if dst.name == 'bopl_agent.c':
            (old, new), = pairs
            pairs = [(old, new + LATCH_C)]
            applied.append(dst)
        original(src, dst, pairs)
    seat.patch = patch
    try:
        seat.build(tmp)
    finally:
        seat.patch = original
    require(len(applied) == 1, 'latch log not compiled in')
    linux = tmp / 'Linux'
    require(not [p for p in linux.rglob('*') if 'steam_api' in p.name.lower()], 'private player carries a Steam API library')
    require(sha256(files(tmp)['shadow']) == Q32_SHA, 'q32 drift')


def files(tmp):
    data = tmp / 'Linux/BoplBattle_Data'
    plugins = data / 'Plugins/x86_64'
    return dict(game=tmp / 'Linux/BoplBattle.x86_64', assembly=data / 'Managed/Assembly-CSharp.dll',
                library=plugins / 'libbopl_agent.so', shadow=plugins / 'libbopl_sim_q32.so')


def archive(tmp, d, seat, mode):
    """Production's archiver itself: --freeze-launch before the launch, --verify-launch after, even after an abort."""
    f = files(tmp)
    subprocess.run([sys.executable, '-B', ARCHIVER, d / 'results.jsonl', '--out', d / 'archive', '--game', f['game'],
                    '--library', f['library'], '--shadow-library', f['shadow'], '--agent', d / 'policy.bin',
                    '--seat', str(seat), '--kit', KIT, '--player-log', d / 'Player.log', mode],
                   check=True, stdout=sys.stderr, cwd=d)


def launch(tmp, seat, budget):
    d = tmp / f'{seat}-keyboard'
    d.mkdir(mode=0o700)
    for suffix in ('', '.json'):
        shutil.copyfile(tmp / 'model' / f'policy.bin{suffix}', d / f'policy.bin{suffix}')
    archive(tmp, d, seat, '--freeze-launch')
    plugins = files(tmp)['library'].parent
    env = dict(PATH=os.environ['PATH'], HOME=str(d), XDG_CONFIG_HOME=str(d), XDG_RUNTIME_DIR=str(d), TMPDIR=str(d),
               CUDA_VISIBLE_DEVICES='', LIBGL_ALWAYS_SOFTWARE='1', LD_LIBRARY_PATH=str(plugins), PROBE_DEVICE='keyboard',
               BOPL_AGENT=str(d / 'policy.bin'), BOPL_AGENT_SEED=str(SEED), BOPL_AGENT_SEAT=str(seat), BOPL_AGENT_KIT=KIT,
               BOPL_AGENT_SHADOW='1', BOPL_AGENT_RESULTS=str(d / 'results.jsonl'), BOPL_DEMOLOG='1',
               PROBE_TRACE=str(d / 'trace'), PROBE_LATCH=str(d / 'latch'))
    # Own network namespace: loopback down, no route, no abstract sockets. Private HOME and runtime dir: no Steam pipe.
    command = ['timeout', '-k', '3', str(budget), 'unshare', '--user', f'--map-user={os.getuid()}',
               f'--map-group={os.getgid()}', '--net', './BoplBattle.x86_64', '-batchmode', '-nographics', '-noaudio',
               '-job-worker-count', '1', '-logFile', str(d / 'Player.log')]
    with (d / 'stdout').open('w') as out:
        code = subprocess.run(command, env=env, cwd=tmp / 'Linux', stdout=out, stderr=subprocess.STDOUT).returncode
    if (d / 'results.jsonl').exists():
        shutil.copyfile(d / 'results.jsonl', d / 'results.raw.jsonl')  # the archiver consumes its input
    archive(tmp, d, seat, '--verify-launch')
    require(code == 0, f'player exit {code} within {budget} s; nothing retried')


# ---- verification ----

def check_record(g, seat):
    """The bridge's own round record: identity, seat, kit, clocks, shadow. Returns episode ticks."""
    b, n = seat - 1, g['episode_ticks']
    require(g['agent_id'] == 'policy:' + WEIGHTS_SHA, 'another policy played')
    require(seat_verified(g, str(seat)) is True and g['duel_match'] == 1, 'seat unverified')
    require(kit_verified(g, KIT) is True, 'kit unverified')
    require(g['game_ended'] is True and g['failed'] is False and g['ability_spawns'] is False and g['search'] is None,
            'round did not end cleanly')
    require(g['hitstop_clock'] == 'frozen' and g['seed'] == g['base_seed'] == SEED, 'clock or seed')
    require(g['shadow'] == 'ended' and g['shadow_compared'] == n + 1, f"shadow {g['shadow']} {g['shadow_compared']}/{n + 1}")
    agent, = g['agents']
    require(agent['failed'] is False and agent['player'] == seat and agent['index'] == b
            and agent['team'] == g['players'][b]['team'] and agent['kit'] == [16, 28, 14], 'agent entry')
    require(agent['policy_clock'] == {'observation_delay_ticks': 0, 'repeat': REPEAT}, f"policy clock {agent['policy_clock']}")
    require(agent['decisions'] == g['decisions'] == g['timing']['bridge_decision_ticks'] == (n + REPEAT - 1) // REPEAT,
            'decision count')
    require(g['warmup_ticks'] == WARMUP and g['level_ticks'] == n + WARMUP and g['max_episode_ticks'] == LIMIT
            and 0 < n < LIMIT, 'episode length or cap')
    return n


def check_production(row, record, manifest, manifest_sha, hashes, seat, policy):
    """Production's verdict on its own freeze: files unchanged, seat, kit and fixed D0 policy all verified."""
    require((manifest['seat'], manifest['kit'], manifest['agent'], manifest['frames']) == (str(seat), KIT, str(policy), False)
            and 'catalog' not in manifest['files'], 'manifest')
    frozen = {key: entry['sha256'] for key, entry in manifest['files'].items()}
    require(frozen == hashes and frozen['model'] == WEIGHTS_SHA, 'launch files drifted')
    require(fixed_policy_verified(record, manifest) is True, 'fixed policy unverified on the raw record')
    require(row['seat_verified'] is True and row['kit_verified'] is True and row['fixed_policy_verified'] is True
            and row['failed'] is False, 'archiver did not verify seat, kit and fixed policy')
    require((row['b'], row['agent_sha256'], row['sidecar_sha256'], row['seat_expected'], row['kit_expected'])
            == ('policy:' + WEIGHTS_SHA, WEIGHTS_SHA, frozen['sidecar'], str(seat), KIT), 'archived identity')
    require((row['game_sha256'], row['assembly_sha256'], row['library_sha256'], row['shadow_library_sha256'])
            == tuple(frozen[key] for key in ('game', 'assembly', 'library', 'shadow_library'))
            and row['launch_manifest_sha256'] == manifest_sha, 'archived binaries')


def check_log(log, seat, n):
    """Physical ordering, synthetic device samples, and the absence of Steam, desync or later exceptions."""
    spawns = re.findall(r'^SPAWNLOG P(\d+) team (\d+) spawn#(\d+) at \(([^,]+),([^)]+)\)', log, re.M)
    require([s[:3] for s in spawns] == [('1', '1', '0'), ('2', '5', '1')] and float(spawns[0][3]) < 0 < float(spawns[1][3]),
            'spawn order')
    events = re.findall(r'^PROBE tick=(\d+) P(\d+) bound=True raw=\d+,(\w+) edge=(\w+)', log, re.M)
    require(events == [(tick, str(3 - seat), down, edge) for tick, down, edge in
                       [('215', 'True', 'False'), ('241', 'True', 'True'), ('280', 'False', 'False')]], 'keyboard samples')
    require(f'BOPL_AGENT_SEAT: match 1 request {seat} bot P{seat} base seed {SEED}\n' in log
            and re.search(rf'^BOPL_AGENT: policy:{WEIGHTS_SHA}(?: \([^)\n]*\))? joins as player {seat} \(team \d, abilities {KIT}\)',
                          log, re.M),
            'seat or kit line')
    require(f'shadow in sync for the whole round: {n + 1} ticks compared, {n} stepped' in log
            and not re.search(r'DESYNC|shim tick failed|BOPL_AGENT_KIT: invalid', log), 'shadow or shim')
    require('could not log onto steam' in log and 'DllNotFoundException: steam_api64' in log, 'Steam API was not absent')
    require('Exception' not in log[log.index('SPAWNLOG'):], 'exception after spawning')
    return spawns


def check_packets(rows, latch, wire, b):
    """Every shim packet against the replay wire and an independent replay of the legacy hold latch.

    rows: the shim trace (episode tick, player, decisions, encoded tick, angle, buttons); latch: (episode tick,
    aim, buttons and hold heads, fresh, hold_left after); wire: the replay's (angle, buttons) from level tick 240.
    Multi-slot packets are counted, never assumed away.
    """
    require(len(rows) == len(latch) == len(wire) and rows, f'{len(rows)} trace, {len(latch)} latch, {len(wire)} wire rows')
    masks, slots, holds, multi = Counter(), Counter(), Counter(), []
    left, held = 0, None
    for e, (row, state, sent) in enumerate(zip(rows, latch, wire)):
        origin = e // REPEAT * REPEAT
        angle, buttons = row[4:]
        require(row[:4] == (e, b, e // REPEAT + 1, origin), f'tick {e}: trace {row}')  # D0: encoded tick is the decision tick
        require((angle, buttons) == tuple(sent), f'tick {e}: shim sent {row[4:]}, replay holds {tuple(sent)}')
        require(row[4:] == rows[origin][4:] and state[1:] == latch[origin][1:], f'tick {e}: packet changed inside a decision')
        require(state[0] == e and 0 <= angle < 256 and 0 <= buttons < 16, f'tick {e}: latch {state}')
        masks[buttons] += 1
        slots[(buttons & 14).bit_count()] += 1
        if e != origin:
            continue
        aim, head, hold, fresh, after = state[1:]
        require(aim == angle and 0 <= hold < len(HOLD_LENGTHS), f'tick {e}: heads {state}')
        if left:  # latched: the button head is ignored and masked to the held combination
            require((fresh, head, hold, buttons, after) == (0, held, 0, held, left - 1), f'tick {e}: broken latch {state}')
        else:
            require((fresh, buttons, after) == (1, head, HOLD_LENGTHS[hold] - 1), f'tick {e}: broken fresh decision {state}')
            held = head
            holds[hold] += 1
        left = after
        if (buttons & 14).bit_count() > 1 and len(multi) < 5:
            multi.append([e, buttons])
    return dict(packets=len(rows), decisions=(len(rows) + REPEAT - 1) // REPEAT, first_encoder_ticks=[r[3] for r in rows[:20:REPEAT]],
                button_masks={str(k): masks[k] for k in sorted(masks)}, slots_per_packet={str(k): slots[k] for k in sorted(slots)},
                multi_slot_packets=sum(v for k, v in slots.items() if k > 1), first_multi_slot=multi,
                fresh_hold_choices={str(k): holds[k] for k in sorted(holds)})


def table(path, width):
    rows = [tuple(map(int, line.split())) for line in path.read_text().splitlines()]
    require(all(len(row) == width for row in rows), f'malformed {path.name}')
    return rows


def verify(tmp, seat):
    seat_module = seat_probe()
    d, b = tmp / f'{seat}-keyboard', seat - 1
    g, = [json.loads(line) for line in (d / 'results.raw.jsonl').read_text().splitlines() if line.strip()]
    row, = [json.loads(line) for line in (d / 'archive/games.jsonl').read_text().splitlines() if line.strip()]
    manifest_path = d / 'archive/results-launch.json'
    manifest = json.loads(manifest_path.read_text())
    f = files(tmp)
    hashes = {key: sha256(p) for key, p in dict(game=f['game'], assembly=f['assembly'], library=f['library'],
                                                shadow_library=f['shadow'], model=d / 'policy.bin',
                                                sidecar=d / 'policy.bin.json').items()}
    require(hashes['sidecar'] == sha256(tmp / 'model/policy.bin.json') and hashes['shadow_library'] == Q32_SHA, 'staged inputs')
    n = check_record(g, seat)
    check_production(row, g, manifest, sha256(manifest_path), hashes, seat, d / 'policy.bin')
    spawns = check_log((d / 'Player.log').read_text(), seat, n)
    m, inputs = seat_module.decode(g['replay'])
    require(Path(g['replay']).is_relative_to(d) and row['replay_sha256'] == m['sha256'] == sha256(row['replay']), 'replay copy')
    require(m['source'] == g['source_hash'] and m['catalog'] == g['catalog_hash'], 'replay identity')
    require((m['level'], m['mode'], m['stocks'], m['seed']) == (g['level'], g['game_mode'], g['stocks'], WORLD_SEED)
            == (0, 0, 0, WORLD_SEED) and len(m['players']) == 2 and m['ticks'] == n + WARMUP, 'replay header')
    for i, (player, replay) in enumerate(zip(g['players'], m['players'])):
        require(all(player[k] == replay[k] for k in ('id', 'team', 'keyboard', 'abilities')) and player['team'] == (1, 5)[i]
                and player['keyboard'] == (i != b) and player['abilities'] == ([16, 28, 14] if i == b else [4, 14, 2])
                and replay['color'] == int(i == b), f'player {i + 1} roster')
    require(not inputs['delay'].any() and not inputs['buttons'][:WARMUP].any() and not inputs['angle'][:WARMUP].any(),
            'warmup was not neutral')
    human = inputs[WARMUP:, 1 - b]
    require((human['buttons'][:20] == 513).all() and (human['buttons'][20:] == 128).all(), 'keyboard packets')
    wire = [(int(a['angle']), int(a['buttons'])) for a in inputs[WARMUP:, b]]
    packets = check_packets(table(d / 'trace', 6), table(d / 'latch', 6), wire, b)
    # As the dummy probe: Rust reports placeholder identity; one tick past the horizon exposes a truncation.
    with seat_module.ReplayWorld(m, '/dev/null', limit=m['ticks'] + 1, game=f['shadow'], check_identity=False) as w:
        for tick, action in enumerate(inputs, 1):
            w.step(list(zip(action['angle'], action['buttons'])))
            if w.ended:
                break
        state = w.state
        require(w.ended and tick == m['ticks'] and not state.header.flags & (2 | 8), 'q32 replay did not end at the recorded tick')
        require(all(bool(p.flags & 2) == q['won_round'] for p, q in zip(state.players, g['players'])), 'q32 endpoint')
    return dict(bot_seat=seat, synthetic_device='keyboard', delay_ticks=0, kit_request=KIT, **packets,
                shadow_compared=g['shadow_compared'], endpoint_match=True, spawn=int(spawns[b][2]),
                bot_xy=list(map(float, spawns[b][3:])), production=dict(seat_verified=True, kit_verified=True, fixed_policy_verified=True),
                trace_sha256=sha256(d / 'trace'), latch_sha256=sha256(d / 'latch'), replay_sha256=m['sha256'],
                results_sha256=sha256(d / 'results.raw.jsonl'), launch_manifest_sha256=sha256(manifest_path),
                player_log_sha256=sha256(d / 'Player.log'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--static', action='store_true', help='provenance and production fixed-launch check only; '
                      'hashes the checkout Linux build, loads and starts nothing')
    mode.add_argument('--verify', type=Path, metavar='DIR', help='recheck a trusted previous run; loads its q32 library')
    args = parser.parse_args(argv)
    if args.static:
        with tempfile.TemporaryDirectory(prefix='legacy-static-', dir='/tmp') as d:
            base = ROOT / 'game/Builds/Linux'
            report = dict(scope='static; nothing loaded or started', provenance=stage_model(Path(d)), fixed_launch=fixed_launch_static(
                Path(d), base / 'BoplBattle.x86_64', base / 'BoplBattle_Data/Plugins/x86_64/libbopl_agent.so', None))
        print(json.dumps(report, indent=2, sort_keys=True))
        return
    # One bounded attempt. The alarm ends the whole process group, compilers and player included.
    os.setpgrp()
    signal.signal(signal.SIGALRM, lambda *_: os.killpg(0, signal.SIGKILL))
    started = time.monotonic()
    if args.verify:
        tmp, host = args.verify.resolve(), None
        provenance = json.loads((tmp / 'model/provenance.json').read_text())
        require(provenance['derived_sidecar_sha256'] == sha256(tmp / 'model/policy.bin.json')
                == hashlib.sha256(derive_sidecar(Path(str(LEGACY) + '.json').read_bytes())).hexdigest(), 'staged sidecar')
    else:
        signal.alarm(WALL)
        host = guard(10)
        for key in [k for k in os.environ if k not in ('PATH', 'CUDA_VISIBLE_DEVICES', 'LANG')]:
            del os.environ[key]
        tmp = Path(tempfile.mkdtemp(prefix='legacy-runtime-', dir='/tmp'))
        os.environ.update(HOME=str(tmp), TMPDIR=str(tmp), DOTNET_CLI_HOME=str(tmp), DOTNET_CLI_TELEMETRY_OPTOUT='1',
                          DOTNET_NOLOGO='1', OMP_NUM_THREADS='1')
        print(tmp, file=sys.stderr, flush=True)
        provenance = stage_model(tmp)
        build(tmp)
    f = files(tmp)
    fixed = fixed_launch_static(tmp, f['game'], f['library'], f['shadow'])
    legs = []
    for seat in (1, 2):
        if not args.verify:
            guard(3)
            budget = int(min(LEG_WALL, (WALL - 20 - (time.monotonic() - started)) / (3 - seat) - 20))
            require(budget >= 60, 'wall cap exhausted before the leg; nothing retried')
            launch(tmp, seat, budget)
        legs.append(verify(tmp, seat))
    require(sha256(LEGACY) == WEIGHTS_SHA and sha256(Path(str(LEGACY) + '.json')) == SIDECAR_SHA, 'originals changed')
    print(json.dumps(dict(synthetic=True, claim='runtime wiring only; no gameplay or strength claim', run=str(tmp),
                          world_seed=WORLD_SEED, sampler_seed=SEED, map=0, warmup_ticks=WARMUP, repeat=REPEAT,
                          provenance=provenance, fixed_launch=fixed, originals_unchanged=True, sim_sha256=sha256(f['shadow']),
                          player_sha256=sha256(f['game']), instrumented_shim_sha256=sha256(f['library']),
                          instrumented_assembly_sha256=sha256(f['assembly']), host=host,
                          wall_seconds=None if args.verify else round(time.monotonic() - started), legs=legs), indent=2))


if __name__ == '__main__':
    main()
