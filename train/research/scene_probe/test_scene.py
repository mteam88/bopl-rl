"""Synthetic only. No compiler, Unity, artifact, GPU, real q32, replay or checkpoint access."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy  # noqa: F401 -- keep NumPy loaded across the temporary module alias.
import probe_scene as scene

visit, smoke, overlay = scene.visit, scene.smoke, scene.overlay
with patch.dict(sys.modules, probe=visit):
    fake = visit.load('scene_test_player', visit.HERE / 'test_probe.py')

CONTROL = 'FIRST_MAP tick=1 applied=False level=0 build=6 scene=Level1 path=Assets/Scenes/FFA/Level1.unity opt=unset bag=3 forced=False'
TREATMENT = 'FIRST_MAP tick=1 applied=True level=3 build=9 scene=Level4 path=Assets/Scenes/FFA/Level4.unity opt=1 bag=3 forced=False'


def log_for(level, text):
    if level == 3:
        text = (text.replace('round 0 level 0', 'round 0 level 3')
                .replace('-14.37871,8.850175', '-14.18198,20.4104').replace('12.72236,8.658801', '13.45772,19.68103'))
    return text.replace('PROBE tick=215', (TREATMENT if level else CONTROL) + '\nPROBE tick=215')


class Integration(fake.Synthetic):
    def setUp(self):
        super().setUp()
        self.old_verify = smoke.verify
        self.calls, self.guards, self.alarms = [], [], []
        self.change = {}
        guard = patch.object(visit, 'launch_blockers', return_value=[])
        guard.start()
        self.addCleanup(guard.stop)

    def stage_build(self):
        scratch = tempfile.TemporaryDirectory(dir='/tmp', prefix=visit.PREFIX)
        self.addCleanup(scratch.cleanup)
        tmp = Path(scratch.name)
        q32 = tmp / 'made-up-q32'
        q32.write_bytes(self.q32)
        smoke.stage_model(tmp)

        def seat_build(target, *, frames, adapt_sources):
            self.assertTrue(frames)
            self.assertEqual(target, tmp)
            select = tmp / 'CharacterSelectHandler.cs'
            select.write_text('TryStartGame_inner(); return;\n' + overlay.SELECT)
            (tmp / 'SeatProbe.cs').write_text(overlay.TICK + ' if (PROBE_ABORT) {}\n++resultFrames >= 3')
            (tmp / 'Updater.cs').write_text('RlAgent.AfterTick(); SeatProbe.Tick();')
            (tmp / 'PerfHud.cs').write_text('SeatProbe.Start(); SeatProbe.Frame();')
            sources = [select, tmp / 'Updater.cs', tmp / 'PerfHud.cs']
            extras = adapt_sources(tmp, sources)
            self.assertEqual(sources[0], tmp / 'FirstMap_CharacterSelectHandler.cs')
            self.assertEqual(extras, [tmp / 'FirstMap_SeatProbe.cs', overlay.HERE / 'FirstMap.cs'])
            (tmp / 'train').mkdir()
            seat.patch(None, tmp / 'train/bopl_agent.c', [('unused', 'trace')])
            for key, path in smoke.files(tmp).items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(self.q32 if key == 'shadow' else b'made-up ' + key.encode())

        seat = SimpleNamespace(build=seat_build, patch=lambda _, dst, pairs: dst.write_text(pairs[0][1]))
        with patch.multiple(smoke, _seat=seat, Q32=q32):
            scene.build(tmp)
            self.assertIs(seat.build, seat_build)
        self.assertIn(smoke.LATCH_C, (tmp / 'train/bopl_agent.c').read_text())
        return tmp

    def stage(self):
        tmp = self.stage_build()
        with patch.object(visit, 'new_visit', side_effect=[fake.VISIT, fake.VISIT[:-1] + 'e']):
            pin = scene.freeze(tmp)
        return tmp, pin

    def player(self, command, **kw):
        d = kw['cwd'].parent
        self.assertTrue((d.parent / 'legs.started').is_file())
        seat = int(kw['env']['BOPL_AGENT_SEAT'])
        level = {'control': 0, 'treatment': 3}[d.name]
        faults = self.change.get((d.name, seat), {})
        player = fake.Player(d, smoke.sha256(d / 'plan.json'), only=seat,
                             record=lambda r: r.update(level=faults.get('record', level)),
                             replay=lambda m, b: m.update(level=faults.get('replay', level)),
                             log=lambda text: faults.get('log', lambda x: x)(log_for(level, text)),
                             frames=faults.get('frames'), code=faults.get('code', 0))
        result = player(command, **kw)
        self.calls.extend(player.calls)
        return result

    def attempt(self, tmp, pin):
        return scene.process(tmp, pin, launch=True, run=self.player, guard=lambda: self.guards.append(True), bound=self.alarms.append)

    def test_full_two_pairs(self):
        tmp, pin = self.stage()
        expected = scene.pinned(tmp, pin)
        self.assertEqual(expected['order'], ['control', 'treatment'])
        self.assertEqual((tmp / 'plan.json').stat().st_mode & 0o777, 0o444)
        result = self.attempt(tmp, pin)
        self.assertEqual(self.alarms, [560, 560])
        self.assertEqual(self.guards, [True] * 4)
        self.assertEqual(result, scene.process(tmp, pin))
        self.assertEqual([c['env']['BOPL_AGENT_SEED'] for c in self.calls], ['143101', '143102', '143201', '143202'])
        self.assertEqual(len({c['session'] for c in self.calls}), 4)
        for i, c in enumerate(self.calls):
            name = expected['order'][i // 2]
            self.assertEqual(c['cwd'], tmp / name / 'Linux')
            self.assertEqual(c['env'], expected['pairs'][name]['launches'][i % 2]['env'])
            self.assertTrue(c['plan_pinned'] and c['marker'] and c['manifest']['frames'])
            self.assertEqual(c['env']['BOPL_LEVEL_SET'], '3')
            self.assertNotIn('BOPL_FORCE_LEVEL', c['env'])
            self.assertEqual(c['env'].get('PROBE_FIRST_MAP'), '1' if i >= 2 else None)
            self.assertEqual(c['env']['BOPL_AGENT_SEAT'], str(i % 2 + 1))
            self.assertTrue({'--net', '--user', '-batchmode', '-nographics'} <= set(c['command']))
            pair = result['pairs'][name]
            self.assertEqual(len(pair['plan_controls']), 14)
            self.assertEqual((pair['reconcile']['exit'], pair['reconcile']['reconciled']), (1, False))
            self.assertEqual(pair['reconcile']['report']['legs'][i % 2]['problems'], ['round 0: frames'])
            leg = pair['legs'][i % 2]
            self.assertEqual((leg['level'], leg['first_tick']), (3, TREATMENT) if i >= 2 else (0, CONTROL))
            self.assertTrue(leg['authored_spawns_verified'] and leg['endpoint_match'])
            self.assertEqual(leg['delay_ticks'], 0)
        with self.assertRaisesRegex(scene.Refused, 'already attempted'):
            self.attempt(tmp, pin)
        (tmp / 'control/legs.closed').write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError, 'joint exit'):
            scene.process(tmp, pin)

    def test_second_treatment_journal_must_match_raw(self):
        tmp, pin = self.stage()
        self.attempt(tmp, pin)
        journal = tmp / 'treatment/archive/games.jsonl'
        clean = journal.read_bytes()
        for key in ('decisions', 'players'):
            with self.subTest(key=key):
                rows = [json.loads(line) for line in clean.splitlines()]
                if key == 'decisions':
                    rows[1].pop(key)
                else:
                    for player in rows[1][key]:
                        player['won_round'] = not player['won_round']
                journal.write_text(''.join(json.dumps(row) + '\n' for row in rows))
                with self.assertRaisesRegex(ValueError, 'journal mismatch: ' + key):
                    scene.process(tmp, pin)

    def test_wrong_pin_and_repin(self):
        tmp, pin = self.stage()
        with self.assertRaisesRegex(scene.Refused, 'wrong joint'):
            self.attempt(tmp, '0' * 64)
        plan = scene.pinned(tmp, pin)
        plan['pairs']['control']['launches'][0]['env']['PROBE_FIRST_MAP'] = '1'
        p = tmp / 'plan.json'
        p.chmod(0o600)
        p.write_bytes(visit.plan_bytes(plan))
        with self.assertRaisesRegex(scene.Refused, 'joint plan, files'):
            self.attempt(tmp, smoke.sha256(p))
        self.assertFalse((tmp / 'legs.started').exists())

    def test_joint_pin_binds_second_visit_before_first(self):
        tmp, pin = self.stage()
        p = tmp / 'treatment/plan.json'
        data = p.read_text()
        p.chmod(0o600)
        p.write_text(data.replace('"map": 3', '"map": 0'))
        with self.assertRaisesRegex(scene.Refused, 'does not describe'):
            self.attempt(tmp, pin)
        self.assertFalse(self.calls or (tmp / 'legs.started').exists())

    def test_source_copy_drift(self):
        tmp, pin = self.stage()
        (tmp / 'FirstMap_SeatProbe.cs').write_bytes((tmp / 'SeatProbe.cs').read_bytes())
        with self.assertRaisesRegex(ValueError, 'wrong overlay'):
            self.attempt(tmp, pin)

    def test_compiler_rejects_stub(self):
        original = overlay.adapt_sources
        with patch.object(overlay, 'adapt_sources', lambda *a: original(*a) + [overlay.HERE / 'TestHarness.cs']):
            with self.assertRaisesRegex(ValueError, 'compiler inputs'):
                self.stage_build()

    def test_dead_tick_hook_refused_even_with_overlay(self):
        tmp = self.stage_build()
        (tmp / 'Updater.cs').write_text('RlAgent.AfterTick();')
        with self.assertRaisesRegex(ValueError, 'missing callback: Updater'):
            scene.freeze(tmp)

    def test_manifest_drift_before_dispatch(self):
        tmp, pin = self.stage()
        original = visit.archive

        def changed(d, leg_dir, leg, session, mode):
            original(d, leg_dir, leg, session, mode)
            p = d / 'archive' / f'{session}-launch.json'
            m = json.loads(p.read_bytes())
            m['files']['assembly']['sha256'] = '0' * 64
            p.write_text(json.dumps(m))
        with patch.object(visit, 'archive', changed), self.assertRaisesRegex(ValueError, 'prelaunch file'):
            self.attempt(tmp, pin)
        self.assertFalse(self.calls)

    def test_duplicate_visits(self):
        tmp = self.stage_build()
        with patch.object(visit, 'new_visit', return_value=fake.VISIT), self.assertRaisesRegex(ValueError, 'duplicate sessions'):
            scene.freeze(tmp)

    def test_no_treatment_if_control_already_switched(self):
        self.change['control', 1] = dict(log=lambda t: t.replace(CONTROL, TREATMENT))
        tmp, pin = self.stage()
        with self.assertRaisesRegex(ValueError, 'first-map witness'):
            self.attempt(tmp, pin)
        self.assertEqual(len(self.calls), 2)
        self.assertFalse((tmp / 'treatment/legs.started').exists())
        self.assertFalse((tmp / 'legs.closed').exists())

    def test_independent_scene_failures(self):
        for old, new, message in (
                (TREATMENT, '', 'first-map witness'), (TREATMENT, TREATMENT + '\n' + TREATMENT, 'first-map witness'),
                ('tick=1 applied', 'tick=2 applied', 'first-map witness'), ('opt=1', 'opt=unset', 'first-map witness'),
                ('forced=False', 'forced=True', 'first-map witness'), ('bag=3', 'bag=0', 'first-map witness'),
                ('build=9', 'build=6', 'first-map witness'), ('FFA/Level4', 'FFA/Level1', 'first-map witness'),
                ('-14.18198,20.4104', '-14.37871,8.850175', 'spawn geometry'),
                ('13.45772,19.68103', '13.45772,19.68113', 'spawn geometry'),
                ('round 0 level 3 seed', 'round 0 level 0 seed', 'round start'),
                ('round 0 level 3 ended:', 'round 0 level 0 ended:', 'shadow level')):
            with self.subTest(old=old, new=new):
                self.change['treatment', 2] = dict(log=lambda text: text.replace(old, new))
                tmp, pin = self.stage()
                with self.assertRaisesRegex(ValueError, message):
                    self.attempt(tmp, pin)
                self.assertFalse((tmp / 'legs.closed').exists())

    def test_raw_mismatches(self):
        def wrong_frame(events):
            events[1]['level'] = 0
            return events
        for fault, message in ((dict(replay=0), 'replay header'), (dict(record=0), 'replay header'),
                               (dict(record=0, replay=0), 'replay header'),
                               (dict(frames=wrong_frame), 'mismatched level')):
            with self.subTest(fault=fault):
                tmp, pin = self.stage()
                self.change['treatment', 1] = fault
                with self.assertRaisesRegex(ValueError, message):
                    self.attempt(tmp, pin)
                self.assertIs(smoke.verify, self.old_verify)
                self.assertFalse((tmp / 'legs.closed').exists())

    def test_treatment_exit_spends_both(self):
        tmp, pin = self.stage()
        self.change['treatment', 1] = dict(code=4)
        with self.assertRaisesRegex(ValueError, 'player exit 4'):
            self.attempt(tmp, pin)
        self.assertTrue((tmp / 'control/legs.closed').exists())
        self.assertTrue((tmp / 'treatment/legs.started').exists())
        self.assertFalse((tmp / 'legs.closed').exists())
        with self.assertRaises(scene.Refused):
            self.attempt(tmp, pin)
        self.assertEqual(len(self.calls), 3)

    def test_pause_each_leg(self):
        tmp, pin = self.stage()
        with patch.object(visit, 'launch_blockers', side_effect=[[], [], [], ['paused']]):
            with self.assertRaisesRegex(ValueError, 'paused'):
                self.attempt(tmp, pin)
        self.assertEqual(len(self.calls), 3)

    def test_env_override_or_missing_isolation(self):
        original = visit.launch
        for field in ('BOPL_FORCE_LEVEL', 'PROBE_FIRST_MAP', 'OTHER', '--net'):
            with self.subTest(field=field):
                tmp, pin = self.stage()

                def corrupted(d, plan, leg, budget, run):
                    def edit(command, **kwargs):
                        if field == '--net':
                            command.remove(field)
                        else:
                            kwargs['env'][field] = '3'
                        return run(command, **kwargs)
                    return original(d, plan, leg, budget, edit)
                with patch.object(visit, 'launch', corrupted), self.assertRaisesRegex(ValueError, 'override|drift'):
                    self.attempt(tmp, pin)
                self.assertFalse(self.calls)

    def test_unchanged_cli_preflight_refusal(self):
        import contextlib
        import io
        with patch.object(visit, 'preflight', side_effect=scene.Refused('blocked')) as checked, \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(scene.main(['prepare']), 2)
            checked.assert_called_once_with('prepare')


if __name__ == '__main__':
    unittest.main()
