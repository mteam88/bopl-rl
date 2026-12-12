"""Synthetic only. The production archiver (Tools/play_vs_agent_results.py) writes a
disposable journal from made-up bridge records, then reconcile.py reads it back.
No game, player, checkpoint, device, artifact or GPU."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import reconcile as rec

ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
PYTHON = [sys.executable, '-B']
KIT = '16,28,14'


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Visit:
    """One disposable install plus archive directory, and a two-leg plan for it."""

    def __init__(self, case, human_kit=KIT):
        tmp = tempfile.TemporaryDirectory(prefix='visit-audit-')
        case.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.out = self.d / 'out'
        self.files = dict(game=b'player', assembly=b'assembly', library=b'shim', shadow_library=b'q32', model=b'weights')
        self.extra = {}
        self.install()
        self.plan = dict(schema=rec.SCHEMA, purpose='development', visit='synthetic', stocks=0, files=self.hashes(), legs=[
            dict(leg=f'A{seat}', pair='A', bot_seat=seat, seed=seat * 1001, map=0, bot_kit=KIT,
                 human_kit=human_kit, human_keyboard=True, rounds=1) for seat in (1, 2)])

    def install(self):
        root = self.d / 'install'
        self.paths = dict(game=root / 'BoplBattle.x86_64', assembly=root / 'BoplBattle_Data/Managed/Assembly-CSharp.dll',
                          library=root / 'libbopl_agent.so', shadow_library=root / 'libbopl_sim_q32.so',
                          model=root / 'policy.bin', sidecar=root / 'policy.bin.json')
        sidecar = json.dumps(dict(weights_sha256=sha(self.files['model']), **self.extra,
                                  config=dict(learner_delay_ticks=0, observation_delay_ticks=0))).encode()
        for key, data in dict(self.files, sidecar=sidecar).items():
            self.paths[key].parent.mkdir(parents=True, exist_ok=True)
            self.paths[key].write_bytes(data)

    def hashes(self):
        return {k: sha(p.read_bytes()) for k, p in self.paths.items()}

    def record(self, session, seat, seed, r, winner):
        human = 3 - seat
        players = [dict(id=i, team=i, agent=i == seat, keyboard=i != seat, abilities=[16, 28, 14],
                        won_round=i == winner) for i in (1, 2)]
        actor = dict(agent=str(self.paths['model']), agent_id='policy:' + sha(self.files['model']), kit_choice=KIT,
                     kit=[16, 28, 14], player=seat, index=seat - 1, team=seat, failed=False,
                     policy_clock=dict(observation_delay_ticks=0, repeat=4))
        replay = self.d / f'replay-{session}-{r}.rep'
        replay.write_bytes(f'{session} {r}'.encode())
        return dict(kind='round', round=r, level=0, seed=seed + r, base_seed=seed, agent=actor['agent'],
                    agent_id=actor['agent_id'], kit_choice=KIT, kit=[16, 28, 14], agent_player=seat, agent_index=seat - 1,
                    bots=1, agents=[actor], seat_request=str(seat), duel_seat=seat, duel_match=1, players=players,
                    winner=winner, draw=winner is None, human_won=winner == human, allied=False, episode_ticks=6,
                    level_ticks=246, warmup_ticks=240, decisions=2, replay=str(replay), stocks=0, game_mode=0,
                    failed=False, ability_spawns=False, hitstop_clock='frozen', game_ended=True, search=None,
                    shadow='ended', shadow_compared=7, shadow_report='ok', timing={}, time='synthetic')

    @staticmethod
    def frames(session, record):
        r, first = record['round'], 33 + 3 * record['round']
        start = dict(kind='start', session=session, round=r, seed=record['seed'], level=record['level'],
                     agent_index=record['agent_index'], batch=False, capture=False, focused=True)
        ledger = dict(Valid=True, Errors=0, Frequency=1000, FirstFrame=first, ClosingFrame=first + 3,
                      TerminalFrame=first + 2, Round=r, Frames=3, Ticks=6, Decisions=2, ZeroTickFrames=1,
                      MultiTickFrames=1, MultiDecisionFrames=0, MaxTicksPerFrame=5, MaxDecisionsPerFrame=1,
                      Over60Hz=1, Over30Hz=1, TerminalMs=500., P50Ms=10., P95Ms=500., P99Ms=500., MaxMs=500.)
        return start, dict(start, kind='frames', errors='None', ledger=ledger,
                           trace=[[first, 10, 1, 1], [first + 1, 5, 0, 0], [first + 2, 500, 5, 1]])

    def play(self, session, seat, seed, *, rounds=1, unfinished=0, kit=KIT, frames=True, shadow=True, log=True,
             log_extra='', edit=None, frame_edit=None, before_verify=None, winner=None, out=None):
        """Freeze, pretend the bridge ran, verify and archive: the launcher's sequence without a game."""
        out = out or self.out
        out.mkdir(exist_ok=True)
        results, player_log = out / f'.session-{session}.jsonl', out / 'Player.log'
        cmd = [*PYTHON, str(ROOT / 'Tools/play_vs_agent_results.py'), str(results), '--out', str(out),
               '--game', str(self.paths['game']), '--library', str(self.paths['library']),
               '--agent', str(self.paths['model']), '--seat', str(seat), '--kit', kit, '--player-log', str(player_log)]
        cmd += ['--frames'] * frames + ['--shadow-library', str(self.paths['shadow_library'])] * shadow
        subprocess.run([*cmd, '--freeze-launch'], check=True, capture_output=True, env=ENV)
        lines, records, events = [f'BOPL_AGENT_SEAT: match 1 request {seat} bot P{seat} base seed {seed}'], [], []
        for r in range(rounds + unfinished):
            record = self.record(session, seat, seed, r, winner)
            if edit:
                edit(record)
            start, end = self.frames(session, record)
            lines.append(f"BOPL_AGENT: round {r} level {record['level']} seed {record['seed']}")
            if r >= rounds:
                events += [start, dict(start, kind='abort', reason='quit')]
                continue
            if frame_edit:
                frame_edit(end)
            lines += [f'BOPL_AGENT: round {r} first row kills/deaths 0', f'BOPL_AGENT: round {r} terminal row kills/deaths 0']
            records.append(record)
            events += [start, end]
        if log:
            player_log.write_text('\n'.join([*lines, log_extra, '']))
        if records:
            results.write_text(''.join(json.dumps(x) + '\n' for x in records))
        if events and frames:
            Path(str(results) + '.frames.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
        if before_verify:
            before_verify()
        return subprocess.run([*cmd, '--verify-launch'], capture_output=True, text=True, env=ENV)

    def both(self, **second):
        self.play('s1', 1, 1001)
        self.play('s2', second.pop('seat', 2), 2002, **second)
        return self

    def rows(self, session, change):
        journal = self.out / 'games.jsonl'
        rows = [json.loads(line) for line in journal.read_text().splitlines()]
        for row in rows:
            if row['session'] == session:
                change(row)
        journal.write_text(''.join(json.dumps(row) + '\n' for row in rows))

    def report(self, notes=None, dirs=None, plan=None):
        plan_file = self.d / 'plan.json'
        plan_file.write_text(json.dumps(plan or self.plan))
        notes_file = None
        if notes is not None:
            notes_file = self.d / 'notes.json'
            notes_file.write_text(json.dumps(dict(visit='synthetic', entries=[
                dict(session=s, leg=leg, note='synthetic') for s, leg in notes])))
        return rec.reconcile(plan_file, dirs or [self.out], notes_file)


def leg(report, name):
    return next(x for x in report['legs'] if x['leg'] == name)


def human(record):
    return next(p for p in record['players'] if not p['agent'])


def clock(record, **change):
    record['agents'][0]['policy_clock'].update(change)


class Reconcile(unittest.TestCase):
    def test_clean_pair(self):
        v = Visit(self).both()
        report = v.report()
        self.assertTrue(report['reconciled'], report)
        self.assertEqual(report['summary'], dict(legs=2, legs_machine_consistent=2, pairs_balanced=1, attempts=2,
                                                 extra_attempts=0, unaccounted_attempts=0, manually_accounted_attempts=0))
        self.assertEqual([(a['session'], a['leg'], a['attribution'], a['state']) for a in report['attempts']],
                         [('s1', 'A1', 'machine', 'terminal_row'), ('s2', 'A2', 'machine', 'terminal_row')])
        self.assertEqual(report['plan_sha256'], sha((v.d / 'plan.json').read_bytes()))
        # The command line prints the same report and refuses another plan.
        cmd = [*PYTHON, str(HERE / 'reconcile.py'), str(v.d / 'plan.json'), str(v.out)]
        done = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
        self.assertEqual((done.returncode, json.loads(done.stdout)), (0, json.loads(json.dumps(report))))
        done = subprocess.run([*cmd, '--plan-sha256', '0' * 64], capture_output=True, text=True, env=ENV)
        self.assertEqual((done.returncode, done.stdout), (2, ''))

    def test_outcomes_do_not_reach_the_report(self):
        reports = []
        for winner in (1, 2):
            v = Visit(self)
            v.play('s1', 1, 1001, winner=winner)
            v.play('s2', 2, 2002, winner=winner)
            self.assertEqual({json.loads(x)['outcome'] for x in (v.out / 'games.jsonl').read_text().splitlines()}, {'a', 'b'})
            reports.append(v.report())
        self.assertTrue(reports[0]['reconciled'])
        self.assertEqual(*reports)

    def test_one_fault_fails_only_its_leg(self):
        def post(change):
            return dict(after=lambda v: v.rows('s2', change))

        def install(**files):
            def run(v):
                v.files.update({k: x for k, x in files.items() if k != 'extra'})
                v.extra = files.get('extra', {})
                v.install()
            return dict(before=run)

        def unlink(pattern):
            return dict(after=lambda v: [f.unlink() for f in v.out.glob(pattern)])

        def append(pattern):
            return dict(after=lambda v: [f.write_bytes(f.read_bytes() + b' ') for f in v.out.glob(pattern)])

        cases = {
            'map': (dict(edit=lambda r: r.update(level=5)), 'round 0: map'),
            'human kit': (dict(edit=lambda r: human(r).update(abilities=[4, 14, 2])), 'round 0: human kit'),
            'human device': (dict(edit=lambda r: human(r).update(keyboard=False)), 'round 0: human device'),
            'delay 9': (dict(edit=lambda r: clock(r, observation_delay_ticks=9)), 'round 0: D0 and repeat 4'),
            'repeat 2': (dict(edit=lambda r: clock(r, repeat=2)), 'round 0: D0 and repeat 4'),
            'boolean delay': (dict(edit=lambda r: clock(r, observation_delay_ticks=False)), 'round 0: D0 and repeat 4'),
            'no clock': (dict(edit=lambda r: r['agents'][0].update(policy_clock=None)), 'round 0: D0 and repeat 4'),
            'warmup': (dict(edit=lambda r: r.update(warmup_ticks=0)), 'round 0: D0 and repeat 4'),
            'search row': (dict(edit=lambda r: r.update(search=dict(budget='1,2,3'))), 'round 0: search off'),
            'search log': (dict(log_extra='BOPL_AGENT_SEARCH: budget 1,2,3 on the shadow world'), 'Player.log has BOPL_AGENT_SEARCH'),
            'search refused': (dict(log_extra='BOPL_AGENT_SEARCH=1,2,3: bad; the agent plays the raw policy'), 'Player.log has BOPL_AGENT_SEARCH'),
            'seat not applied': (dict(log_extra='BOPL_AGENT_SEAT: request 2 not applied; not an eligible local duel'), 'Player.log has BOPL_AGENT_SEAT'),
            'frames disabled': (dict(log_extra='BOPL_AGENT_FRAMES: disabled: io'), 'Player.log has BOPL_AGENT_FRAMES'),
            'no player log': (dict(log=False), 'no archived Player.log'),
            'shadow desync': (dict(edit=lambda r: r.update(shadow='desync')), 'round 0: shadow'),
            'shadow off': (dict(edit=lambda r: r.update(shadow=None, shadow_compared=0)), 'round 0: shadow'),
            'shadow count': (dict(edit=lambda r: r.update(shadow_compared=6)), 'round 0: shadow'),
            'no shadow library': (dict(shadow=False), 'launch files differ'),
            'bridge failed': (dict(edit=lambda r: r.update(failed=True)), 'round 0: bridge failure'),
            'shim ended first': (dict(edit=lambda r: r.update(game_ended=False)), 'round 0: Unity game not ended'),
            'pickups': (dict(edit=lambda r: r.update(ability_spawns=True)), 'round 0: rules'),
            'stock hitstop': (dict(edit=lambda r: r.update(hitstop_clock='stock')), 'round 0: rules'),
            'stocks': (dict(edit=lambda r: r.update(stocks=2)), 'round 0: rules'),
            'team rank': (dict(edit=lambda r: [p.update(team=3 - p['id']) for p in r['players']]), 'round 0: bot seat'),
            'same seat twice': (dict(seat=1), 'launch seat'),
            'other kit': (dict(kit='2,4,14'), 'launch kit'),
            'no frames': (dict(frames=False), 'launch without frames'),
            'unfocused frames': (dict(frame_edit=lambda e: e.update(focused=False)), 'round 0: frames'),
            'capture frames': (dict(frame_edit=lambda e: e.update(capture=True)), 'round 0: frames'),
            'extra round': (dict(rounds=2), '2 terminal rows for 1 planned rounds'),
            'unfinished start': (dict(unfinished=1), 'Player.log round starts differ'),
            'other weights': (install(model=b'other'), 'launch files differ'),
            'other sidecar': (install(extra=dict(note=1)), 'round 0: policy, sidecar or build hash'),
            'other assembly': (install(assembly=b'older'), 'round 0: policy, sidecar or build hash'),
            'other shim': (install(library=b'stale'), 'launch files differ'),
            'launch manifest removed': (unlink('s2-launch.json'), 'launch manifest missing or unreadable'),
            'launch manifest edited': (append('s2-launch.json'), 'round 0: launch manifest hash'),
            'replay removed': (unlink('s2-r0-*.rep'), 'round 0: replay file'),
            'replay edited': (append('s2-r0-*.rep'), 'round 0: replay file'),
            'frame archive edited': (append('s2-frames.jsonl'), 'round 0: frames'),
            'player log removed': (unlink('s2-Player.log'), 'no archived Player.log'),
            'stored seat flag forged': (post(lambda row: [p.update(team=3 - p['id']) for p in row['players']]), 'round 0: bot seat'),
            'stored frame flag forged': (dict(frame_edit=lambda e: e.update(focused=False), after=lambda v: v.rows(
                's2', lambda row: row['active_frames'].update(verified=True, error=None))), 'round 0: frames'),
            'missing column': (post(lambda row: row.pop('search')), 'round 0: search off'),
            'second finished session': (dict(after=lambda v: v.play('s3', 2, 2002)), 'terminal rows in several sessions: s2, s3'),
            'launch inputs drifted': (dict(before_verify='drift'), 'no terminal rows attributed by seed'),
        }
        for name, (how, expected) in cases.items():
            with self.subTest(name):
                how = dict(how)
                v = Visit(self)
                before, after = how.pop('before', None), how.pop('after', None)
                v.play('s1', 1, 1001)
                if before:
                    before(v)
                if how.get('before_verify') == 'drift':
                    how['before_verify'] = lambda: v.paths['model'].write_bytes(b'changed during play')
                v.play('s2', how.pop('seat', 2), 2002, **how)
                if after:
                    after(v)
                report = v.report()
                self.assertFalse(report['reconciled'])
                self.assertTrue(leg(report, 'A1')['machine_consistent'], leg(report, 'A1'))
                self.assertFalse(leg(report, 'A2')['machine_consistent'])
                self.assertTrue(any(expected in p for p in leg(report, 'A2')['problems']), leg(report, 'A2'))
                self.assertFalse(report['pairs'][0]['balanced'])
                kept = [a for a in report['attempts'] if a['session'] == 's2']
                self.assertTrue(kept and all(a['leg'] == 'A2' and a['attribution'] == 'machine' for a in kept), kept)

    def test_drifted_session_stays_raw_and_visible(self):
        v = Visit(self)
        v.play('s1', 1, 1001)
        done = v.play('s2', 2, 2002, before_verify=lambda: v.paths['model'].write_bytes(b'changed'))
        self.assertIn('launch inputs changed', done.stderr)
        (attempt,) = [a for a in v.report()['attempts'] if a['session'] == 's2']
        self.assertEqual((attempt['state'], attempt['evidence']['raw_results_unmerged'], attempt['evidence']['log_first_row']),
                         ('no_terminal_row', True, True))

    def test_wrong_seed_is_nobodys_leg(self):
        v = Visit(self).both(edit=lambda r: r.update(base_seed=7))
        report = v.report()
        self.assertFalse(report['reconciled'])
        self.assertIn('session s2: several base seeds, not attributable', report['problems'])
        self.assertEqual(leg(report, 'A2')['problems'], ['no terminal rows attributed by seed'])
        self.assertEqual(report['summary']['unaccounted_attempts'], 1)

    def test_failed_starts_and_extras_are_kept(self):
        v = Visit(self)
        v.play('early', 1, 1001, rounds=0)               # opened, seat line only, quit
        v.play('abort', 1, 1001, rounds=0, unfinished=1)  # round started, no first row
        v.both()
        report = v.report()
        self.assertTrue(report['reconciled'], report)
        self.assertEqual(leg(report, 'A1')['attempts'], 3)
        states = {a['session']: (a['leg'], a['attribution'], a['state'], a['evidence']['frames']) for a in report['attempts']}
        self.assertEqual(states['early'], ('A1', 'machine', 'no_round_started', []))
        self.assertEqual(states['abort'], ('A1', 'machine', 'no_terminal_row', ['start', 'abort']))

        v.play('blind', 2, 2002, rounds=0, log=False)     # launch manifest only: no seed anywhere
        v.play('warm', 1, 4242)                           # finished round on an unplanned seed
        report = v.report()
        self.assertFalse(report['reconciled'])
        self.assertEqual(report['summary']['legs_machine_consistent'], 2)
        self.assertEqual({a['session'] for a in report['attempts'] if a['attribution'] is None}, {'blind', 'warm'})

        report = v.report(notes=[('blind', 'A2'), ('warm', None), ('paper', None)])
        self.assertTrue(report['reconciled'], report)
        self.assertEqual(report['summary'], dict(legs=2, legs_machine_consistent=2, pairs_balanced=1, attempts=7,
                                                 extra_attempts=2, unaccounted_attempts=0, manually_accounted_attempts=3))
        manual = {a['session']: a['leg'] for a in report['attempts'] if a['attribution'] == 'manual'}
        self.assertEqual(manual, dict(blind='A2', warm=None, paper=None))
        self.assertTrue(all(e['evidence'] == 'operator statement, not checked' for e in report['manual']))

        for notes, problem in (([('warm', 'A1')], 'session warm: note disagrees with the machine seed'),
                               ([('s1', 'A2')], 'session s1: note disagrees with the machine seed'),
                               ([('s1', None)], 'session s1: note disagrees with the machine seed'),
                               ([('blind', 'A1'), ('blind', 'A2')], 'session blind: notes name several legs')):
            report = v.report(notes=notes)
            self.assertFalse(report['reconciled'])
            self.assertIn(problem, report['problems'])

    def test_a_note_cannot_supply_a_finished_leg(self):
        v = Visit(self)
        v.play('s1', 1, 1001)
        v.play('s2', 2, 2002, log=False, frames=False, edit=lambda r: r.pop('base_seed'))
        report = v.report(notes=[('s2', 'A2')])
        self.assertEqual([(a['leg'], a['attribution']) for a in report['attempts'] if a['session'] == 's2'], [('A2', 'manual')])
        self.assertEqual(leg(report, 'A2')['problems'], ['no terminal rows attributed by seed'])
        self.assertFalse(report['reconciled'])

    def test_free_human_kit_must_match_across_legs(self):
        other = lambda r: human(r).update(abilities=[4, 14, 2])
        v = Visit(self, human_kit='free')
        v.play('s1', 1, 1001, edit=other)
        v.play('s2', 2, 2002, edit=other)
        self.assertTrue(v.report()['reconciled'])
        v = Visit(self, human_kit='free')
        v.play('s1', 1, 1001, edit=other)
        v.play('s2', 2, 2002)
        report = v.report()
        self.assertEqual([x['machine_consistent'] for x in report['legs']], [True, True])
        self.assertEqual(report['pairs'], [dict(pair='A', balanced=False, problems=['human kit differs between or within legs'])])
        self.assertFalse(report['reconciled'])

    def test_archives_and_journal_damage(self):
        v = Visit(self)
        v.play('s1', 1, 1001, out=v.d / 'leg1')
        v.play('s2', 2, 2002, out=v.d / 'leg2')
        dirs = [v.d / 'leg1', v.d / 'leg2']
        self.assertTrue(v.report(dirs=dirs)['reconciled'])
        self.assertFalse(v.report(dirs=dirs[:1])['reconciled'])
        (v.d / 'leg2/s1-Player.log').write_text('copied')
        self.assertIn('session s1 has files in several archives', v.report(dirs=dirs)['problems'])
        (v.d / 'leg2/s1-Player.log').unlink()
        with (v.d / 'leg2/games.jsonl').open('a') as f:
            f.write('{"session": \n')
        report = v.report(dirs=dirs)
        self.assertEqual(report['problems'], ['games.jsonl line 2: unreadable row, not attributable'])
        self.assertEqual((report['reconciled'], report['summary']['legs_machine_consistent']), (False, 2))
        with self.assertRaisesRegex(ValueError, 'not a directory'):
            v.report(dirs=[v.d / 'absent'])

    def test_multiple_pairs_and_rounds(self):
        v = Visit(self).both()
        v.plan['legs'] += [dict(x, leg='B'+str(i), pair='B', seed=1001*(i+2), rounds=3)
                           for i, x in enumerate(v.plan['legs'], 1)]
        for seat in (1, 2):
            v.play(f's{seat+2}', seat, (seat+2)*1001, rounds=3)
        report = v.report()
        self.assertTrue(report['reconciled'], report)
        self.assertEqual((report['summary']['pairs_balanced'], report['summary']['attempts']), (2, 8))
        v.rows('s4', lambda r: r.update(duel_match=2) if r['round'] == 1 else None)
        self.assertIn('rows span several matches', leg(v.report(), 'B2')['problems'])

    def test_global_stream_faults_with_valid_individual_traces(self):
        v = Visit(self)
        for item in v.plan['legs']:
            item['rounds'] = 2
            v.play(item['leg'], item['bot_seat'], item['seed'], rounds=2)
        self.assertTrue(v.report()['reconciled'])
        archive = v.out / 'A2-frames.jsonl'
        original = archive.read_bytes()
        for fault in ('interleaved frame stream', 'overlapping round frames'):
            with self.subTest(fault):
                events = [json.loads(x) for x in original.splitlines()]
                if fault.startswith('interleaved'):
                    events[1], events[2] = events[2], events[1]
                else:
                    for k in ('FirstFrame', 'ClosingFrame', 'TerminalFrame'):
                        events[-1]['ledger'][k] -= 1
                    for interval in events[-1]['trace']:
                        interval[0] -= 1
                data = ''.join(json.dumps(e) + '\n' for e in events).encode()
                for path in (archive, v.out / '.session-A2.jsonl.frames.jsonl'):
                    path.write_bytes(data)
                ledgers = {e['round']: e['ledger'] for e in events if e['kind'] == 'frames'}
                v.rows('A2', lambda r: r['active_frames'].update(sha256=sha(data), ledger=ledgers[r['round']]))
                report = v.report()
                self.assertFalse(report['reconciled'])
                self.assertEqual(leg(report, 'A2')['problems'], [f'session A2: {fault}'])
                self.assertEqual(report['summary']['attempts'], 4)

    def test_round_marker_reconciliation(self):
        v = Visit(self).both()
        log = v.out / 's2-Player.log'
        original = log.read_text()
        for change, expected in [
                (original + 'BOPL_AGENT: round 0 level 0 seed 2002\n', 'duplicated round markers'),
                (original.replace('level 0', 'level 5'), 'level or seed differs'),
                (original.replace('first row', 'other'), 'round starts differ'),
                (original + 'BOPL_AGENT: round 2 first row\n', 'round marker without start'),
                (original + 'BOPL_AGENT: round 2 terminal row\n', 'terminal evidence without journal row')]:
            with self.subTest(expected):
                log.write_text(change)
                report = v.report()
                self.assertFalse(report['reconciled'])
                self.assertIn(expected, str(report['problems'] + leg(report, 'A2')['problems']))
                if 'round 2' in change:
                    self.assertEqual(report['attempts'][-1]['round'], 2)

    def test_hidden_terminal_cannot_be_a_restart(self):
        v = Visit(self).both()
        for suffix, data, reason in [
                ('x-Player.log', 'BOPL_AGENT: round 0 level 0 seed 1001\nBOPL_AGENT: round 0 terminal row\n', 'terminal evidence'),
                ('x-frames.jsonl', (v.out/'s1-frames.jsonl').read_text().replace('"s1"', '"x"'), 'terminal evidence'),
                ('.session-x.jsonl', '{}\n', 'unmerged raw'),
                ('.session-x.jsonl.frames.jsonl', '{}\n', 'missing or conflicting'),
                ('x-r0-replay.rep', 'orphan', 'terminal evidence')]:
            with self.subTest(suffix):
                target = v.out / suffix
                target.write_text(data)
                report = v.report(notes=[('x', 'A1')])
                target.unlink()
                self.assertFalse(report['reconciled'])
                self.assertIn(reason, str(report['problems']))
                self.assertEqual(report['summary']['attempts'], 3)

    def test_malformed_and_inconsistent_journal(self):
        v = Visit(self).both()
        journal = v.out / 'games.jsonl'
        original = journal.read_bytes()
        for change in [lambda r: r.update(round=[]), lambda r: r.update(round=True),
                       lambda r: r.update(duel_match={}), lambda r: r.update(active_frames=[]),
                       lambda r: r['players'][0].update(keyboard=False),
                       lambda r: r['players'][0].update(abilities=[4, 14, 2])]:
            journal.write_bytes(original)
            v.rows('s2', change)
            report = v.report()
            self.assertFalse(report['reconciled'])
            self.assertFalse(leg(report, 'A2')['machine_consistent'])

    def test_plan_is_refused(self):
        v = Visit(self)

        def change(**top):
            return dict(copy.deepcopy(v.plan), **top)

        def legs(first=None, second=None):
            plan = copy.deepcopy(v.plan)
            plan['legs'][0].update(first or {})
            plan['legs'][1].update(second or {})
            return plan

        one = copy.deepcopy(v.plan)
        del one['legs'][1]
        loose = copy.deepcopy(v.plan)
        del loose['files']['shadow_library']
        cases = [
            (change(purpose='confirmation'), 'only a development pilot'), (change(purpose='holdout'), 'only a development pilot'),
            (change(schema='visit_audit/0'), 'plan schema'), (change(stocks=True), 'stocks'), (change(note='x'), 'plan keys'),
            (change(files=dict(v.plan['files'], model='ABC')), 'files: SHA-256'), (loose, 'files: SHA-256'),
            (one, 'one leg per bot seat'), (legs(second=dict(bot_seat=1)), 'one leg per bot seat'),
            (legs(second=dict(map=3)), 'legs differ'), (legs(second=dict(bot_kit='2,4,14')), 'legs differ'),
            (legs(second=dict(human_kit='free')), 'legs differ'), (legs(second=dict(human_keyboard=False)), 'legs differ'),
            (legs(second=dict(rounds=2)), 'legs differ'), (legs(second=dict(seed=1001)), 'own seed'),
            (legs(second=dict(leg='A1')), 'duplicate leg'), (legs(dict(bot_seat=True)), 'bot_seat'),
            (legs(dict(seed=-1)), 'seed uint32'), (legs(dict(map=124), dict(map=124)), 'map: Unity level'),
            (legs(dict(bot_kit='random'), dict(bot_kit='random')), 'bot_kit'),
            (legs(dict(bot_kit='free'), dict(bot_kit='free')), 'bot_kit'),
            (legs(dict(bot_kit='1,4,2'), dict(bot_kit='1,4,2')), 'bot_kit'),
            (legs(dict(human_kit='16, 28,14'), dict(human_kit='16, 28,14')), 'human_kit'),
            (legs(dict(rounds=0), dict(rounds=0)), 'rounds'), (legs(dict(extra=1)), 'leg keys'),
        ]
        for plan, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                v.report(plan=plan)
        (v.d / 'plan.json').write_text(json.dumps(change(purpose='confirmation')))
        v.out.mkdir()
        done = subprocess.run([*PYTHON, str(HERE / 'reconcile.py'), str(v.d / 'plan.json'), str(v.out)],
                              capture_output=True, text=True, env=ENV)
        self.assertEqual((done.returncode, done.stdout), (2, ''))
        self.assertIn('only a development pilot', done.stderr)
        for notes, message in (([('s1', 'B9')], 'note leg must be planned'),):
            with self.assertRaisesRegex(ValueError, message):
                v.report(notes=notes)


if __name__ == '__main__':
    unittest.main()
