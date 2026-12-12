"""Synthetic only. A stand-in player writes made-up bridge output; the production archiver, the legacy
smoke's own verifier and reconcile.py then run unmodified on it. Starts no game, builds nothing, loads no
plugin, and reads no checkpoint, capture or artifact: the pinned weights, sidecar and q32 are replaced by
made-up bytes for every test."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import probe

smoke, rec = probe.smoke, probe.rec
VISIT = 'synthetic-controls-20261212T000000Z-0123abcd'
PLAY = [(105, 1, 0), (7, 6, 2), (0, 0, 0), (200, 15, 1), (64, 8, 4), (3, 12, 0)]  # fresh (aim, buttons, hold)
INPUT = np.dtype([('angle', 'u1'), ('buttons', '<u2'), ('delay', 'u1')])
OK = dict(affinity=[5], nice=19, cuda='', threads=dict.fromkeys(probe.THREADS, '1'), no_bytecode=True, asserts=True,
          inherited=[])
HOST = dict(affinity=[5], nice=19, cuda='', paused=[], disk_free=29 * 2**30, ram_available=6 * 2**30, cpu_busy=0.05)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def packets(seat):
    """Shim trace, latch log and replay wire for PLAY, as the legacy hold latch would send them."""
    rows, latch, wire = [], [], []
    for aim, buttons, hold in PLAY:
        length = smoke.HOLD_LENGTHS[hold]
        for k in range(length):
            state = (aim, buttons, hold, 1, length - 1) if k == 0 else (aim, buttons, 0, 0, length - 1 - k)
            for _ in range(smoke.REPEAT):
                e = len(rows)
                rows.append((e, seat - 1, e // smoke.REPEAT + 1, e // smoke.REPEAT * smoke.REPEAT, aim, buttons))
                latch.append((e, *state))
                wire.append((aim, buttons))
    return rows, latch, wire


def frame_events(session, record, live):
    """A start and a frames row as bridge/RlFrameStream.cs writes them, with RlFrameLedger's arithmetic."""
    n, first, freq = record['episode_ticks'], 301, 1000
    per_frame, trace, done = [1] * 10 + [0, 2] + [1] * (n - 12), [], 0
    for i, ticks in enumerate(per_frame):
        trace.append([first + i, 16, ticks, (done + ticks + 3) // 4 - (done + 3) // 4])
        done += ticks
    ms = sorted(1000. * row[1] / freq for row in trace)
    start = dict(kind='start', session=session, round=record['round'], seed=record['seed'], level=record['level'],
                 agent_index=record['agent_index'], batch=not live, capture=not live, focused=live)
    ledger = dict(Valid=True, Errors=0, Frequency=freq, FirstFrame=first, ClosingFrame=first + len(trace),
                  TerminalFrame=trace[-1][0], Round=record['round'], Frames=len(trace), Ticks=done,
                  Decisions=sum(row[3] for row in trace), ZeroTickFrames=sum(row[2] == 0 for row in trace),
                  MultiTickFrames=sum(row[2] > 1 for row in trace), MultiDecisionFrames=sum(row[3] > 1 for row in trace),
                  MaxTicksPerFrame=max(row[2] for row in trace), MaxDecisionsPerFrame=max(row[3] for row in trace),
                  Over60Hz=sum(row[1] * 60 > freq for row in trace), Over30Hz=sum(row[1] * 30 > freq for row in trace),
                  TerminalMs=1000. * trace[-1][1] / freq, MaxMs=ms[-1],
                  **{f'P{p}Ms': ms[int((len(ms) - 1) * (p / 100.) + .5)] for p in (50, 95, 99)})
    return [start, dict(start, kind='frames', errors='None', ledger=ledger, trace=trace)]


class FakeSeat:
    """Stands in for ../seat_runtime/probe.py, so smoke.verify's replay half runs without a replay or a library."""

    @staticmethod
    def decode(path):
        data = Path(path).read_bytes()
        m = json.loads(data)
        inputs = np.zeros((m['ticks'], 2), INPUT)
        for tick, both in enumerate(m.pop('wire')):
            for i, (angle, buttons) in enumerate(both):
                inputs[tick, i] = (angle, buttons, 0)
        return dict(m, sha256=sha(data)), inputs

    class ReplayWorld:
        def __init__(self, m, *_, **__):
            self.left, self.ended = m['ticks'], False
            self.state = SimpleNamespace(header=SimpleNamespace(flags=0),
                                         players=[SimpleNamespace(flags=2 * won) for won in m['won']])

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def step(self, _):
            self.left -= 1
            self.ended = self.left == 0


class Player:
    """Stands in for the Unity player: writes what RlAgent.cs, RlFrameStream.cs and the probe patches write.

    A fault (record, log, frames or replay edit, an exit code, live frame flags) applies to bot seat `only`.
    """

    def __init__(self, tmp, pin, only=2, live=False, code=0, record=None, log=None, frames=None, replay=None, winner=1):
        self.tmp, self.pin, self.only, self.live, self.code, self.winner = tmp, pin, only, live, code, winner
        self.edits, self.calls = dict(record=record, log=log, frames=frames, replay=replay), []

    def __call__(self, command, *, env, cwd, stdout, stderr):
        d, seat, seed = Path(env['HOME']), int(env['BOPL_AGENT_SEAT']), int(env['BOPL_AGENT_SEED'])
        results = Path(env['BOPL_AGENT_RESULTS'])
        session, b, faulty = results.stem[9:], seat - 1, seat == self.only
        manifest = self.tmp / 'archive' / f'{session}-launch.json'
        self.calls.append(dict(command=command, env=dict(env), cwd=cwd, session=session, results_absent=not results.exists(),
                               plan_pinned=sha((self.tmp / 'plan.json').read_bytes()) == self.pin,
                               marker=(self.tmp / 'legs.started').is_file(),
                               manifest=json.loads(manifest.read_text()) if manifest.is_file() else None))
        log = Path(command[command.index('-logFile') + 1])
        head = ['could not log onto steam, either it is not started', 'System.DllNotFoundException: steam_api64 assembly',
                f'BOPL_AGENT_SEAT: match 1 request {seat} bot P{seat} base seed {seed}',
                f'BOPL_AGENT: policy:{smoke.WEIGHTS_SHA} (kit 16,28,14) joins as player {seat} '
                f'(team {(1, 5)[b]}, abilities 16,28,14), base seed {seed}']
        if faulty and self.code:
            log.write_text('\n'.join([*head, '']))  # died before a round started
            return SimpleNamespace(returncode=self.code)
        rows, latch, wire = packets(seat)
        n = len(rows)
        for name, table in (('PROBE_TRACE', rows), ('PROBE_LATCH', latch)):
            Path(env[name]).write_text(''.join(' '.join(map(str, row)) + '\n' for row in table))
        players = [dict(id=i + 1, team=(1, 5)[i], agent=i == b, keyboard=i != b, won_round=i + 1 == self.winner,
                        abilities=[16, 28, 14] if i == b else [4, 14, 2]) for i in range(2)]
        active = [[(0, 513 if e < 20 else 128) if i != b else wire[e] for i in range(2)] for e in range(n)]
        m = dict(level=0, mode=0, stocks=0, seed=smoke.WORLD_SEED, source='src', catalog='cat', ticks=n + smoke.WARMUP,
                 players=[dict(p, color=int(i == b)) for i, p in enumerate(players)], won=[p['won_round'] for p in players],
                 wire=[[(0, 0), (0, 0)]] * smoke.WARMUP + active)
        if faulty and self.edits['replay']:
            self.edits['replay'](m, b)
        replay = d / 'replays/replay1.rep'
        replay.parent.mkdir()
        replay.write_text(json.dumps(m))
        agent = dict(agent=env['BOPL_AGENT'], agent_id='policy:' + smoke.WEIGHTS_SHA, kit_choice=env['BOPL_AGENT_KIT'],
                     kit=[16, 28, 14], player=seat, index=b, team=players[b]['team'], failed=False, decisions=n // 4,
                     policy_clock=dict(observation_delay_ticks=0, repeat=4), max_episode_ticks=10800)
        record = dict(kind='round', round=0, level=0, seed=seed, base_seed=seed, agent=agent['agent'], agent_id=agent['agent_id'],
                      kit_choice=agent['kit_choice'], kit=[16, 28, 14], agent_player=seat, agent_index=b, bots=1, agents=[agent],
                      seat_request=str(seat), duel_seat=seat, duel_match=1, observed_sudden_death=False, game_ended=True,
                      ability_spawns=False, players=players, winner=self.winner, draw=False, winner_team=(1, 5)[self.winner - 1],
                      human_won=self.winner != seat, agent_won=self.winner == seat, allied=False, episode_ticks=n,
                      level_ticks=n + smoke.WARMUP, warmup_ticks=smoke.WARMUP, max_episode_ticks=10800, decisions=n // 4,
                      replay=str(replay), stocks=0, game_mode=0, source_hash='src', catalog_hash='cat', failed=False,
                      time='2026-12-12T23:59:59.0000000Z', shadow='ended', shadow_compared=n + 1, shadow_report='ok',
                      hitstop_clock='frozen', timing=dict(bridge_decision_ticks=n // 4), search=None)
        if faulty and self.edits['record']:
            self.edits['record'](record)
        human = 3 - seat
        text = '\n'.join([*head, f'BOPL_AGENT: round 0 level 0 seed {seed}',
                          'SPAWNLOG P1 team 1 spawn#0 at (-14.37871,8.850175)', 'SPAWNLOG P2 team 5 spawn#1 at (12.72236,8.658801)',
                          f'PROBE tick=215 P{human} bound=True raw=148,True edge=False',
                          f'PROBE tick=241 P{human} bound=True raw=148,True edge=True',
                          'BOPL_AGENT: round 0 first row kills/deaths 0',
                          f'PROBE tick=280 P{human} bound=True raw=149,False edge=False',
                          'BOPL_AGENT: round 0 terminal row kills/deaths 0',
                          f'BOPL_AGENT_SHADOW: round 0 level 0 ended: shadow in sync for the whole round: {n + 1} ticks compared, {n} stepped', ''])
        log.write_text(self.edits['log'](text) if faulty and self.edits['log'] else text)
        events = frame_events(session, record, self.live)
        if faulty and self.edits['frames']:
            events = self.edits['frames'](events)
        if events is not None:
            Path(str(results) + '.frames.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
        results.write_text(json.dumps(record) + '\n')
        return SimpleNamespace(returncode=0)


class Synthetic(unittest.TestCase):
    def setUp(self):
        source = Path(tempfile.mkdtemp(prefix='vp-test-source-'))
        self.addCleanup(shutil.rmtree, source, True)
        weights = b'made-up weights, not a checkpoint'
        side = json.dumps(dict(weights_sha256=sha(weights), config=dict(
            learner_delay_ticks=9, observation_delay_ticks=9, max_episode_ticks=10800,
            native=dict(env=dict(observation_delay=9, learner_delay=9)))), indent=1).encode()
        (source / 'made-up.bin').write_bytes(weights)
        (source / 'made-up.bin.json').write_bytes(side)
        self.q32 = b'made-up q32'
        for change in (patch.multiple(smoke, LEGACY=source / 'made-up.bin', WEIGHTS_SHA=sha(weights), SIDECAR_SHA=sha(side),
                                      Q32_SHA=sha(self.q32), _seat=FakeSeat), patch.object(probe, 'PAUSES', ()),
                       patch.object(probe.shutil, 'disk_usage', return_value=SimpleNamespace(free=40 * 2**30))):
            change.start()
            self.addCleanup(change.stop)

    def stage(self):
        """What prepare leaves behind, without a build: a private run directory and its frozen plan."""
        tmp = Path(tempfile.mkdtemp(prefix=probe.PREFIX, dir='/tmp'))
        self.addCleanup(shutil.rmtree, tmp, True)
        for key, path in smoke.files(tmp).items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.q32 if key == 'shadow' else b'made-up ' + key.encode())
        smoke.stage_model(tmp)
        return tmp, probe.freeze_plan(tmp, VISIT)

    def visit(self, after=None, **faults):
        tmp, pin = self.stage()
        player = Player(tmp, pin, **faults)
        probe.run_legs(tmp, pin, run=player, guard=lambda: None)
        if after:
            after(tmp)
        return tmp, pin, player, probe.evaluate(tmp, pin)


class Preflight(Synthetic):
    def test_reviewed_sources_are_the_pinned_ones(self):
        self.assertEqual(probe.source_drift(), [])
        with patch.dict(probe.REVIEWED, {'Tools/play_vs_agent_frames.py': '0' * 64, 'train/absent.py': '0' * 64}):
            self.assertEqual(probe.source_drift(), ['Tools/play_vs_agent_frames.py', 'train/absent.py'])

    def test_process_must_arrive_pinned(self):
        self.assertEqual(probe.process_blockers(OK), [])
        for change in (dict(affinity=[4, 5]), dict(affinity=[8]), dict(nice=18), dict(cuda=None), dict(cuda='0'),
                       dict(threads=dict(OK['threads'], OMP_NUM_THREADS=None)), dict(threads=dict(OK['threads'], MKL_NUM_THREADS='2')),
                       dict(threads=dict(OK['threads'], OPENBLAS_NUM_THREADS='')), dict(no_bytecode=False), dict(asserts=False),
                       dict(inherited=['BOPL_AGENT_SEARCH'])):
            self.assertEqual(len(probe.process_blockers(dict(OK, **change))), 1, change)
        state = probe.process_state(dict(BOPL_LEVEL_SET='0', PROBE_ABORT='1', HOME='/x', OMP_NUM_THREADS='1'))
        self.assertEqual((state['inherited'], state['cuda'], state['threads']['MKL_NUM_THREADS']),
                         (['BOPL_LEVEL_SET', 'PROBE_ABORT'], None, None))

    def test_refusal_names_every_reason_and_probes_nothing_more(self):
        bad = dict(OK, nice=0, cuda='0', inherited=['BOPL_AGENT_SEARCH'])
        with patch.object(probe, 'process_state', return_value=bad), patch.object(probe, 'source_drift', return_value=['x.py']), \
                patch.object(smoke, 'host_state', return_value=dict(HOST, cpu_busy=0.97, nice=0, cuda='0')), \
                patch.object(probe.shutil, 'which', return_value=None), patch.object(probe, 'namespace_blockers') as namespace:
            with self.assertRaises(probe.Refused) as refused:
                probe.preflight('legs')
        self.assertEqual(str(refused.exception), 'legs refused: requires taskset -c 5 nice -n 19; requires CUDA_VISIBLE_DEVICES empty; '
                         'inherited BOPL_AGENT_SEARCH; reviewed source drifted: x.py; missing tool: timeout; missing tool: unshare; '
                         'CPU 5 not idle: 97% busy')
        namespace.assert_not_called()

    def test_host_gate_by_phase(self):
        with patch.object(probe, 'process_state', return_value=OK), patch.object(smoke, 'host_state', return_value=HOST) as host, \
                patch.object(probe.shutil, 'which', return_value='/usr/bin/x'), \
                patch.object(probe, 'namespace_blockers', return_value=[]) as namespace:
            self.assertIsNone(probe.preflight('evaluate')['host'])
            host.assert_not_called()
            for phase in ('prepare', 'legs'):
                self.assertEqual(probe.preflight(phase)['host'], HOST)
            self.assertEqual(namespace.call_count, 2)
            namespace.return_value = ['cannot create a private user and network namespace (unshare)']
            with self.assertRaisesRegex(probe.Refused, 'namespace'):
                probe.preflight('legs')
            for change in (dict(disk_free=28 * 2**30), dict(ram_available=5 * 2**30), dict(cpu_busy=0.2)):
                host.return_value = dict(HOST, **change)
                with self.assertRaises(probe.Refused):
                    probe.preflight('prepare')

    def test_pause_file_blocks_every_phase(self):
        with tempfile.TemporaryDirectory() as d, patch.object(probe, 'PAUSES', (Path(d),)), \
                patch.object(probe, 'process_state', return_value=OK):
            probe.preflight('evaluate')
            (Path(d) / 'PAUSE').touch()
            with self.assertRaisesRegex(probe.Refused, 'paused: ' + d):
                probe.preflight('evaluate')

    def test_only_a_private_run_directory(self):
        tmp, _ = self.stage()
        self.assertEqual(probe.run_dir(tmp), tmp)
        link = tmp.with_name(tmp.name + '-link')
        link.symlink_to(tmp)
        self.addCleanup(link.unlink)
        with tempfile.TemporaryDirectory(prefix='other-', dir='/tmp') as other, tempfile.TemporaryDirectory() as home:
            nested = Path(home) / (probe.PREFIX + 'x')
            nested.mkdir(mode=0o700)
            for bad in (other, nested, link, tmp / 'absent', tmp / 'plan.json', '/tmp'):
                with self.assertRaises(probe.Refused, msg=bad):
                    probe.run_dir(bad)
        os.chmod(tmp, 0o755)
        with self.assertRaises(probe.Refused):
            probe.run_dir(tmp)


class Plan(Synthetic):
    def test_frozen_plan_is_one_reconcile_accepts(self):
        tmp, pin = self.stage()
        data = (tmp / 'plan.json').read_bytes()
        plan = rec.load_plan(data)
        self.assertEqual((pin, plan), (sha(data), probe.load_pinned(tmp, pin)))
        self.assertEqual((plan['purpose'], plan['visit'], plan['stocks']), ('development', VISIT, 0))
        self.assertEqual([(x['leg'], x['bot_seat'], x['seed'], x['map'], x['bot_kit'], x['human_kit'], x['human_keyboard'], x['rounds'])
                          for x in plan['legs']], [('A1', 1, 142101, 0, '16,28,14', '4,14,2', True, 1),
                                                   ('A2', 2, 142202, 0, '16,28,14', '4,14,2', True, 1)])
        self.assertEqual(plan['files']['model'], smoke.WEIGHTS_SHA)
        self.assertNotEqual(plan['files']['sidecar'], smoke.SIDECAR_SHA)  # the derived D0 sidecar, not the original
        sessions = [probe.session_of(plan, x) for x in plan['legs']]
        self.assertEqual(sessions, [VISIT + '-A1', VISIT + '-A2'])
        self.assertTrue(all(probe.session_safe(s) for s in sessions))
        self.assertEqual(os.stat(tmp / 'plan.json').st_mode & 0o777, 0o444)
        with self.assertRaises(FileExistsError):  # frozen once
            probe.freeze_plan(tmp, VISIT)
        self.assertEqual((tmp / 'plan.json').read_bytes(), data)

    def test_names(self):
        self.assertRegex(probe.new_visit(), probe.VISIT)
        self.assertNotEqual(probe.new_visit(), probe.new_visit())
        for bad in ('a-r0-b', 'x-r12-', '', '-a', 'a b', 'a/b', 'a.b', '../a'):
            self.assertFalse(probe.session_safe(bad), bad)
        with self.assertRaisesRegex(ValueError, 'does not accept'):
            probe.freeze_plan(self.stage()[0], 'dev-01')

    def test_legs_need_the_pinned_plan(self):
        tmp, pin = self.stage()
        for bad in ('0' * 64, pin.upper(), pin[:-1], '', None):
            with self.assertRaises(probe.Refused, msg=bad):
                probe.load_pinned(tmp, bad)

        def rewrite(change):
            plan = json.loads((tmp / 'plan.json').read_bytes())
            change(plan)
            os.chmod(tmp / 'plan.json', 0o644)
            (tmp / 'plan.json').write_bytes(probe.plan_bytes(plan))
            return sha(probe.plan_bytes(plan))

        # Someone who can rewrite the plan can pin the rewrite too; it must still describe this run.
        for change in (lambda p: p['legs'][1].update(seed=142101 + 9), lambda p: [x.update(map=3) for x in p['legs']],
                       lambda p: [x.update(bot_kit='2,4,14') for x in p['legs']],
                       lambda p: p.update(visit='synthetic-controls-20261212T000000Z-0123abcd-r1-x'),
                       lambda p: p['files'].update(model='0' * 64)):
            with self.assertRaisesRegex(probe.Refused, 'does not describe this run'):
                probe.load_pinned(tmp, rewrite(change))
        with self.assertRaisesRegex(ValueError, 'only a development pilot'):
            probe.load_pinned(tmp, rewrite(lambda p: p.update(purpose='confirmation')))
        os.chmod(tmp / 'plan.json', 0o644)
        (tmp / 'plan.json').write_bytes(json.dumps(probe.build_plan(tmp, VISIT)).encode())  # same plan, other bytes
        with self.assertRaisesRegex(probe.Refused, 'does not describe this run'):
            probe.load_pinned(tmp, sha((tmp / 'plan.json').read_bytes()))
        # A staged file that changed after the freeze: the old pin no longer describes the run, and nothing launches.
        tmp, pin = self.stage()
        smoke.files(tmp)['library'].write_bytes(b'rebuilt shim')
        player = Player(tmp, pin)
        with self.assertRaisesRegex(probe.Refused, 'does not describe this run'):
            probe.run_legs(tmp, pin, run=player, guard=lambda: None)
        self.assertEqual((player.calls, (tmp / 'legs.started').exists(), (tmp / 'archive').exists()), ([], False, False))


class Build(Synthetic):
    def run_build(self, seat_build, legacy_build):
        seat = SimpleNamespace(build=seat_build)
        with tempfile.TemporaryDirectory() as d, patch.object(smoke, '_seat', seat), patch.object(smoke, 'build', legacy_build):
            try:
                probe.build(Path(d))
            finally:
                self.assertIs(seat.build, seat_build)  # the seat probe is handed back unpatched

    def test_asks_the_seat_probe_for_its_frame_variant(self):
        seen = []

        def seat_build(tmp, frames=False, cadence=False):
            seen.append((frames, cadence))
            (tmp / 'SeatProbe.cs').write_text('if (File.Exists(result) && ++resultFrames >= 3)' if frames else 'if (File.Exists(result))')

        self.run_build(seat_build, lambda tmp: smoke.seat_probe().build(tmp))
        self.assertEqual(seen, [(True, False)])
        for legacy in (lambda tmp: None,                                         # the seat probe was never asked
                       lambda tmp: smoke.seat_probe().build(tmp, True),          # smoke.py changed its call
                       lambda tmp: [smoke.seat_probe().build(tmp) for _ in 'ab']):
            with self.assertRaises(ValueError):
                self.run_build(seat_build, legacy)
        with self.assertRaisesRegex(ValueError, 'not compiled in'):               # the patch text moved
            self.run_build(lambda tmp, frames=False: (tmp / 'SeatProbe.cs').write_text('other'),
                           lambda tmp: smoke.seat_probe().build(tmp))


class Visit(Synthetic):
    def test_headless_pair_is_read_and_refused_for_frames_alone(self):
        with patch.dict(os.environ, VISIT_PROBE_LEAK='1', BOPL_AGENT_SEARCH='8,1,1'):
            tmp, pin, player, report = self.visit()
        json.dumps(report)
        self.assertEqual((report['synthetic'], report['plan_sha256'], report['visit']), (True, pin, VISIT))
        verdict = report['reconcile']
        self.assertEqual((verdict['exit'], verdict['reconciled'], verdict['report']['reconciled']), (1, False, False))
        self.assertEqual([x['problems'] for x in verdict['report']['legs']], [['round 0: frames']] * 2)
        self.assertEqual(verdict['report']['summary'], dict(legs=2, legs_machine_consistent=0, pairs_balanced=0, attempts=2,
                                                            extra_attempts=0, unaccounted_attempts=0, manually_accounted_attempts=0))
        self.assertEqual(len(report['plan_controls']), 14)
        self.assertEqual([(x['leg'], x['bot_seat'], x['bot_seed'], x['session']) for x in report['legs']],
                         [('A1', 1, 142101, VISIT + '-A1'), ('A2', 2, 142202, VISIT + '-A2')])
        for leg in report['legs']:
            self.assertEqual((leg['frames']['production_verified'], leg['frames']['refused_only_by'], leg['frames']['Frames'],
                              leg['frames']['ZeroTickFrames'], leg['frames']['MultiTickFrames']), (False, 'batch, capture or focus', 100, 1, 1))
            self.assertEqual((leg['packets'], leg['decisions'], leg['delay_ticks'], leg['endpoint_match']), (100, 25, 0, True))
            self.assertEqual(leg['production'], dict(seat_verified=True, kit_verified=True, fixed_policy_verified=True))
            self.assertFalse({'Ms', 'ms'} & {key[-2:] for key in leg['frames']})  # no durations
        # One shared production archive: nothing raw left behind, every session file unique.
        self.assertEqual(sorted(p.name for p in (tmp / 'archive').iterdir()), sorted(
            ['games.jsonl'] + [f'{VISIT}-A{i}{suffix}' for i in (1, 2) for suffix in ('-launch.json', '-Player.log', '-frames.jsonl',
                                                                                    '-r0-replay1.rep')]
            + [f'.session-{VISIT}-A{i}.jsonl.frames.jsonl' for i in (1, 2)]))
        # Each launch: plan pinned and marker written first, production freeze already on disk, private and offline.
        self.assertEqual([(c['env']['BOPL_AGENT_SEAT'], c['env']['BOPL_AGENT_SEED']) for c in player.calls],
                         [('1', '142101'), ('2', '142202')])
        for c in player.calls:
            env, d = c['env'], Path(c['env']['HOME'])
            self.assertTrue(c['plan_pinned'] and c['marker'] and c['results_absent'])
            self.assertEqual((c['manifest']['frames'], c['manifest']['seat'], c['manifest']['kit'], sorted(c['manifest']['files'])),
                             (True, env['BOPL_AGENT_SEAT'], '16,28,14', ['assembly', 'game', 'library', 'model', 'shadow_library', 'sidecar']))
            self.assertEqual(c['command'][:6], ['timeout', '--foreground', '-k', '3', c['command'][4], 'unshare'])
            self.assertTrue({'--user', '--net', './BoplBattle.x86_64', '-batchmode', '-nographics', '-noaudio'} <= set(c['command']))
            self.assertEqual((c['cwd'], d.parent, env['BOPL_AGENT_RESULTS']),
                             (tmp / 'Linux', tmp, str(tmp / 'archive' / f".session-{c['session']}.jsonl")))
            self.assertEqual(sorted(env), sorted(
                ['PATH', 'HOME', 'XDG_CONFIG_HOME', 'XDG_RUNTIME_DIR', 'TMPDIR', 'CUDA_VISIBLE_DEVICES', 'LIBGL_ALWAYS_SOFTWARE',
                 'LD_LIBRARY_PATH', 'PROBE_DEVICE', 'BOPL_AGENT', 'BOPL_AGENT_SEED', 'BOPL_AGENT_SEAT', 'BOPL_AGENT_KIT',
                 'BOPL_AGENT_SHADOW', 'BOPL_AGENT_FRAMES', 'BOPL_AGENT_RESULTS', 'BOPL_DEMOLOG', 'PROBE_TRACE', 'PROBE_LATCH',
                 *probe.THREADS]))
            self.assertEqual((env['CUDA_VISIBLE_DEVICES'], env['BOPL_AGENT_FRAMES'], env['PROBE_DEVICE'], env['OMP_NUM_THREADS']),
                             ('', '1', 'keyboard', '1'))
            self.assertTrue(all(env[k] == str(d) for k in ('HOME', 'XDG_CONFIG_HOME', 'XDG_RUNTIME_DIR', 'TMPDIR')))
            self.assertTrue(60 <= int(c['command'][4]) <= smoke.LEG_WALL)
        self.assertEqual(len({c['session'] for c in player.calls} | {c['env']['HOME'] for c in player.calls}), 4)
        # Evaluating again changes nothing, and the command line agrees.
        self.assertEqual(probe.evaluate(tmp, pin), report)
        out = io.StringIO()
        with patch.object(probe, 'process_state', return_value=OK), contextlib.redirect_stdout(out):
            self.assertEqual(probe.main(['evaluate', str(tmp), '--plan-sha256', pin]), 0)
        self.assertEqual(json.loads(out.getvalue()), json.loads(json.dumps(report)))
        with patch.object(probe, 'process_state', return_value=OK), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(probe.main(['evaluate', str(tmp), '--plan-sha256', '0' * 64]), 2)
            self.assertEqual(probe.main(['legs', str(tmp / 'archive'), '--plan-sha256', pin]), 2)
        self.assertIn('not the pinned plan', err.getvalue())

    def test_batch_refusal_does_not_mask_journal_drift(self):
        tmp, pin, _, report = self.visit()
        journal = tmp / 'archive/games.jsonl'
        clean = journal.read_bytes()
        for key, edit in (
                ('decisions', lambda r: r.pop('decisions')),
                ('search', lambda r: r.pop('search')),
                ('game_mode', lambda r: r.update(game_mode=False)),
                ('level_ticks', lambda r: r.update(level_ticks=float(r['level_ticks']))),
                ('source_hash', lambda r: r.update(source_hash='wrong')),
                ('catalog_hash', lambda r: r.update(catalog_hash='wrong')),
                ('ticks', lambda r: r.update(ticks=r['ticks']+1)),
                ('shadow_compared', lambda r: r.update(ticks=r['ticks']+1, shadow_compared=r['shadow_compared']+1)),
                ('players', lambda r: [p.update(won_round=not p['won_round']) for p in r['players']]),
                ('human_keyboard', lambda r: r.update(human_keyboard=[1])),
                ('outcome', lambda r: r.update(outcome='draw'))):
            with self.subTest(key=key):
                rows = [json.loads(line) for line in clean.splitlines()]
                edit(rows[1])
                journal.write_text(''.join(json.dumps(row) + '\n' for row in rows))
                with self.assertRaisesRegex(ValueError, 'journal mismatch: ' + key):
                    probe.evaluate(tmp, pin)
        journal.write_bytes(clean)
        self.assertEqual(probe.evaluate(tmp, pin), report)

    def test_report_carries_no_outcome(self):
        def keys(x):
            if isinstance(x, dict):
                return set(x) | {k for v in x.values() for k in keys(v)}
            return {k for v in x for k in keys(v)} if isinstance(x, (list, tuple)) else set()

        verdicts = []
        for winner in (1, 2):
            tmp, pin, _, report = self.visit(winner=winner)
            self.assertEqual({json.loads(x)['outcome'] for x in (tmp / 'archive/games.jsonl').read_text().splitlines()}, {'a', 'b'})
            self.assertFalse(keys(report) & {'outcome', 'winner', 'winner_team', 'human_won', 'agent_won', 'won', 'won_round',
                                             'draw', 'kills', 'deaths', 'games_won'})
            verdicts.append((report['reconcile']['report']['legs'], report['reconcile']['report']['summary'], report['plan_controls']))
        self.assertEqual(*verdicts)

    def test_one_fault_on_the_second_leg_fails_the_proof(self):
        def clock(g):
            g['agents'][0]['policy_clock']['observation_delay_ticks'] = 9

        def phase(events):
            events[1]['trace'][5][3] += 1
            return events

        def forged(tmp):
            journal = tmp / 'archive/games.jsonl'
            rows = [json.loads(x) for x in journal.read_text().splitlines()]
            rows[1]['active_frames'].update(verified=True, error=None)
            journal.write_text(''.join(json.dumps(x) + '\n' for x in rows))

        stray = 'BOPL_AGENT: round 0 level 0 seed 142101\nBOPL_AGENT: round 0 terminal row\n'
        cases = {
            'nine-tick clock': (dict(record=clock), 'policy clock'),
            'seat not the forced one': (dict(record=lambda g: g.update(seat_request='random')), 'seat unverified'),
            "the legacy smoke's seed": (dict(record=lambda g: g.update(seed=1234, base_seed=1234)), 'clock or seed'),
            'another level': (dict(record=lambda g: g.update(level=3)), 'replay header'),
            'shadow desync': (dict(record=lambda g: g.update(shadow='desync')), 'shadow'),
            'search in the record': (dict(record=lambda g: g.update(search=dict(budget='8,1,1'))), 'did not end cleanly'),
            'packet not on the wire': (dict(replay=lambda m, b: m['wire'][smoke.WARMUP + 9].__setitem__(b, (7, 2))), 'tick 9: shim sent'),
            'exception after spawning': (dict(log=lambda t: t + 'NullReferenceException: x\n'), 'exception after spawning'),
            'quit before the frame closed': (dict(frames=lambda e: [e[0], dict(e[0], kind='abort', reason='quit')]), 'not one start and one frames row'),
            'no frame stream': (dict(frames=lambda e: None), 'frames.jsonl'),
            'frames mechanically wrong': (dict(frames=phase), 'mechanically invalid: decision phase'),
            'frames of another round seed': (dict(frames=lambda e: [dict(x, seed=7) for x in e]), 'mechanically invalid: mismatched seed'),
            'live-flagged frames': (dict(live=True), 'not marked batch and capture'),
            'stored frame flag forged': (dict(after=forged), 'archived frame status'),
            'stamped before the plan': (dict(record=lambda g: g.update(time='2026-12-11T23:59:59.0000000Z')), 'before the plan was frozen'),
            'search line in the log': (dict(log=lambda t: t + 'BOPL_AGENT_SEARCH: budget 8,1,1 on the shadow world\n'), 'other than frames-only refusal'),
            'second round start in the log': (dict(log=lambda t: t + 'BOPL_AGENT: round 1 level 0 seed 142203\n'), 'other than frames-only refusal'),
            'stray session beside the archive': (dict(after=lambda tmp: (tmp / 'archive/stray-Player.log').write_text(stray)), 'other than frames-only refusal'),
            'archived log edited': (dict(after=lambda tmp: (tmp / f'archive/{VISIT}-A2-Player.log').write_text('x')), 'archived Player.log differs'),
            'raw results left unmerged': (dict(after=lambda tmp: (tmp / f'archive/.session-{VISIT}-A2.jsonl').write_text('{}\n')), 'other than frames-only refusal'),
            'player died': (dict(code=1), 'leg A2: player exit 1'),
        }
        for name, (how, expected) in cases.items():
            with self.subTest(name), self.assertRaisesRegex((ValueError, OSError), expected):
                self.visit(**how)

    def test_late_nonzero_exit_cannot_be_recovered_by_evaluate(self):
        tmp, pin = self.stage()
        player = Player(tmp, pin)

        def late_failure(*args, **kwargs):
            result = player(*args, **kwargs)
            return result if len(player.calls) == 1 else SimpleNamespace(returncode=9)

        with self.assertRaisesRegex(ValueError, 'leg A2: player exit 9'):
            probe.run_legs(tmp, pin, run=late_failure, guard=lambda: None)
        self.assertEqual(len((tmp / 'archive/games.jsonl').read_text().splitlines()), 2)
        with self.assertRaisesRegex(FileNotFoundError, 'legs.closed'):
            probe.evaluate(tmp, pin)
        with self.assertRaisesRegex(probe.Refused, 'already attempted'):
            probe.run_legs(tmp, pin, run=player, guard=lambda: None)

    def test_closure_binds_zero_exits_and_original_start(self):
        tmp, pin, _, _ = self.visit()
        receipt = tmp / 'legs.closed'
        good = receipt.read_bytes()
        receipt.write_bytes(good.replace(b'"player_exit": 0', b'"player_exit": 1'))
        with self.assertRaisesRegex(ValueError, 'exit receipt'):
            probe.evaluate(tmp, pin)
        receipt.write_bytes(good)
        with (tmp / 'legs.started').open('a') as marker:
            marker.write(' ')
        with self.assertRaisesRegex(ValueError, 'exit receipt'):
            probe.evaluate(tmp, pin)

    def test_pause_and_artifact_floor_between_legs(self):
        for fault in ('paused', 'artifact disk'):
            tmp, pin = self.stage()
            player = Player(tmp, pin)

            def interrupt():
                if player.calls:
                    if fault == 'paused':
                        (tmp / 'PAUSE').touch()
                    else:
                        probe.shutil.disk_usage.return_value = SimpleNamespace(free=32 * 2**30)

            with patch.object(probe, 'PAUSES', (tmp,)), self.assertRaisesRegex(ValueError, fault):
                probe.run_legs(tmp, pin, run=player, guard=interrupt)
            self.assertEqual(len(player.calls), 1)
            self.assertFalse((tmp / 'legs.closed').exists())

    def test_first_leg_faults_are_seen_too(self):
        with self.assertRaisesRegex(ValueError, 'seat unverified'):
            self.visit(only=1, record=lambda g: g.update(seat_request='random'))
        with self.assertRaisesRegex(ValueError, 'leg A1: player exit 9'):
            self.visit(only=1, code=9)

    def test_nothing_is_retried_and_a_dead_launch_stays_on_record(self):
        tmp, pin = self.stage()
        player = Player(tmp, pin, code=1)
        with self.assertRaisesRegex(ValueError, 'player exit 1'):
            probe.run_legs(tmp, pin, run=player, guard=lambda: None)
        self.assertEqual(len(player.calls), 2)
        kept = {p.name for p in (tmp / 'archive').iterdir()}
        self.assertTrue({f'{VISIT}-A2-launch.json', f'{VISIT}-A2-Player.log'} <= kept, kept)
        again = Player(tmp, pin)
        for attempt in (lambda: probe.run_legs(tmp, pin, run=again, guard=lambda: None), ):
            with self.assertRaisesRegex(probe.Refused, 'already attempted'):
                attempt()
        self.assertEqual(again.calls, [])
        with self.assertRaises((ValueError, OSError)):  # and the half visit is not a proof
            probe.evaluate(tmp, pin)
        # The host guard runs before each leg; a busy host stops the visit there.
        tmp, pin = self.stage()
        player = Player(tmp, pin)

        def busy():
            if player.calls:
                raise ValueError('launch blocked: CPU 5 not idle: 97% busy')

        with self.assertRaisesRegex(ValueError, 'launch blocked'):
            probe.run_legs(tmp, pin, run=player, guard=busy)
        self.assertEqual(len(player.calls), 1)
        with self.assertRaisesRegex(probe.Refused, 'already attempted'):
            probe.run_legs(tmp, pin, run=player, guard=lambda: None)
        # No wall budget left: refuse rather than launch a truncated leg.
        tmp, pin = self.stage()
        player = Player(tmp, pin)
        with self.assertRaisesRegex(ValueError, 'wall cap exhausted'):
            probe.run_legs(tmp, pin, run=player, guard=lambda: None, started=probe.time.monotonic() - probe.LEGS_WALL)
        self.assertEqual(player.calls, [])

    def test_a_live_flagged_archive_reconciles_and_is_not_this_proof(self):
        """The same layout with frames marked live is what reconcile.py accepts. Synthetic: no such launch exists."""
        tmp, pin = self.stage()
        probe.run_legs(tmp, pin, run=Player(tmp, pin, live=True), guard=lambda: None)
        report = rec.reconcile(tmp / 'plan.json', [tmp / 'archive'], plan_sha256=pin)
        self.assertTrue(report['reconciled'], report)
        plan = probe.load_pinned(tmp, pin)
        with self.assertRaisesRegex(ValueError, 'accepted a batch-mode'):
            probe.headless_signature(report, 0, plan, pin)
        with self.assertRaisesRegex(ValueError, 'not marked batch and capture'):
            probe.evaluate(tmp, pin)

    def test_signature_is_exact(self):
        tmp, pin, _, report = self.visit()
        plan, good = probe.load_pinned(tmp, pin), report['reconcile']['report']
        probe.headless_signature(good, 1, plan, pin)

        def changed(path, value):
            other = json.loads(json.dumps(good))
            node = other
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            return other

        for path, value in ((('legs', 1, 'problems'), ['round 0: frames', 'round 0: shadow']), (('legs', 0, 'problems'), []),
                            (('legs', 0, 'session'), None), (('legs', 1, 'attempts'), 2), (('problems',), ['x']),
                            (('summary', 'unaccounted_attempts'), 1), (('attempts', 0, 'attribution'), 'manual'),
                            (('attempts', 1, 'evidence', 'raw_results_unmerged'), True), (('plan_sha256',), '0' * 64),
                            (('manual',), [dict(session='x', leg=None, note='n')]), (('visit',), 'dev-01')):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, 'other than frames-only refusal'):
                probe.headless_signature(changed(path, value), 1, plan, pin)
        for code, other in ((0, good), (1, changed(('reconciled',), True)), (0, changed(('reconciled',), True))):
            with self.assertRaisesRegex(ValueError, 'accepted a batch-mode'):
                probe.headless_signature(other, code, plan, pin)
        with self.assertRaisesRegex(ValueError, 'other than frames-only refusal'):
            probe.headless_signature(good, 2, plan, pin)

    def test_plan_controls_need_every_named_refusal(self):
        tmp, pin, _, report = self.visit()
        plan = probe.load_pinned(tmp, pin)
        self.assertEqual(sorted(report['plan_controls']), sorted(
            ['seats swapped', 'other map', 'other bot kit', 'other human kit', 'gamepad human', 'two rounds', 'other stocks',
             'other seed'] + ['other ' + key for key in rec.FILES]))
        self.assertEqual(sorted(p.name for p in tmp.glob('controls-*')), [])
        real = rec.reconcile
        for dead in ('round 0: map', 'round 0: human device', 'launch files differ', 'no terminal rows attributed by seed'):
            def blind(*args, **kwargs):
                out = real(*args, **kwargs)
                for leg in out['legs']:
                    leg['problems'] = [p for p in leg['problems'] if dead not in p]
                return out

            with self.subTest(dead), patch.object(rec, 'reconcile', blind), self.assertRaisesRegex(ValueError, 'did not fire'):
                probe.plan_controls(tmp, plan)

    def test_smoke_constants_are_handed_back(self):
        before = (smoke.SEED, smoke.check_production)
        with self.assertRaises(ValueError):
            self.visit(record=lambda g: g.update(seat_request='random'))
        self.assertEqual((smoke.SEED, smoke.check_production), before)
        self.assertEqual(smoke.SEED, 1234)
        with probe.adapted(7):
            with self.assertRaisesRegex(ValueError, 'did not request frames'):
                smoke.check_production({}, {}, dict(frames=False))


if __name__ == '__main__':
    unittest.main()
