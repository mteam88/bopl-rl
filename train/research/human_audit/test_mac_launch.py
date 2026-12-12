"""Exercise the actual Bash launcher and Python archiver in a disposable fake bundle."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "Tools"))
from play_vs_agent_results import fixed_policy_verified

ROOT = Path(__file__).resolve().parents[3]


class MacLaunch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix='Mac launch ')
        self.addCleanup(tmp.cleanup)
        self.d = d = Path(tmp.name)
        tools = d / 'Tools'
        tools.mkdir()
        self.script = tools / 'play-vs-agent-mac.sh'
        for name in (self.script.name, 'play_vs_agent_results.py', 'play_vs_agent_frames.py'):
            shutil.copyfile(ROOT / 'Tools' / name, tools / name)
        (d / 'eval').symlink_to(ROOT / 'eval')
        self.art = d / 'native/artifacts/rl'
        self.art.mkdir(parents=True)
        self.human = self.art / 'human'
        (self.art / 'libbopl_agent.dylib').write_text('stale')
        (d / 'native/Cargo.toml').touch()
        app = d / 'Builds/macOS/BoplBattle.app/Contents'
        self.plugins = app / 'Plugins'
        self.plugins.mkdir(parents=True)
        self.lib = self.plugins / 'libbopl_agent.dylib'
        self.lib.write_text('old')
        game = app / 'MacOS/BoplBattle'
        game.parent.mkdir()
        game.touch(mode=0o755)
        assembly = app / 'Resources/Data/Managed/Assembly-CSharp.dll'
        assembly.parent.mkdir(parents=True)
        assembly.write_bytes(b'assembly')
        self.bin = d / 'test model.bin'
        self.bin.write_bytes(b'model')
        self.sidecar = Path(str(self.bin) + '.json')
        self.sidecar.write_text(json.dumps(dict(config=dict(observation_delay_ticks=0, learner_delay_ticks=0,
                                                      loadouts=dict(mode='pool', pool=[1,2,4,14,16,28])),
                                                 weights_sha256=hashlib.sha256(b'model').hexdigest())))
        log = d / 'Library/Logs/Johan Gronvall/BoplBattle/Player.log'
        log.parent.mkdir(parents=True)
        log.write_text('stale')
        self.env = dict(HOME=str(d), PATH=f'{d}:/usr/bin:/bin', PYTHON=sys.executable,
                        BOPL_AGENT_SHADOW='1', ART=str(self.art), MODEL=str(self.bin))
        for cmd, script in {
            'pgrep': '[ "$FAIL" != pgrep ] || exit 2; exit 1',
            'make': '''target=${!#}
[ "$FAIL" != "$target" ] || exit 9
if [ "$target" = agent-mac ]; then echo shim > "$ART/libbopl_agent.dylib";
else echo sim > "$ART/libbopl_sim_q32.dylib"; fi''',
            'codesign': '''file=${!#}
[ "$FAIL" != "$1" ] || exit 8
if [ "$FAIL" = shadow ] && [[ "$file" == *q32* ]]; then exit 7; fi
if [ "$1" = -s ]; then echo signed >> "$file"; else grep -q signed "$file"; fi''',
            'cp': '[ "$FAIL" != cp ] || exit 6; /bin/cp "$@"',
            'open': '''touch "$HOME/opened"
[ "$FAIL" != open ] || exit 5
for arg; do case "$arg" in BOPL_AGENT_FRAMES=1) touch "$HOME/frames";; BOPL_AGENT_RESULTS=*) results=${arg#*=};; esac; done
if [ "$FAIL" = drift ]; then echo changed >> "$MODEL"; fi
if [ "$FAIL" = parse ]; then echo bad > "$results"; exit; fi
echo '{"active_frames":{"verified":true},"players":[{"id":1,"agent":true,"team":1,"abilities":[16,28,14]},{"id":2,"agent":false,"team":2}],"level":1,"seat_request":"1","duel_seat":1,"duel_match":1,"bots":1,"agent_index":0,"agent_player":1,"kit":[16,28,14],"kit_choice":"16,28,14","agents":[{"player":1,"kit":[16,28,14],"kit_choice":"16,28,14"}]}' > "$results"''',
        }.items():
            f = d / cmd
            f.write_text('#!/bin/bash\nset -e\n' + script + '\n')
            f.chmod(0o755)

    def launch(self, fail='', kit='16,28,14'):
        return subprocess.run(['bash', self.script, self.bin, '--no-picker', '--seat', '1', '--kit', kit],
                              env=dict(self.env, FAIL=fail), cwd=self.d, capture_output=True, text=True)

    def test_preinstall_failures(self):
        for fail in ('pgrep', 'agent-mac', 'agent-shadow-lib-mac', 'cp', '-s', '--verify', 'shadow'):
            with self.subTest(fail=fail):
                self.assertNotEqual(self.launch(fail).returncode, 0)
                self.assertFalse((self.d / 'opened').exists())
                self.assertEqual(self.lib.read_text(), 'old')
                self.assertEqual(list(self.plugins.glob('.install.*')), [])

    def test_bad_kit(self):
        for kit in ('random,4,2', '1,4,2', '2,4', '2,4,14,5', '39,4,2', '12,4,2'):
            with self.subTest(kit=kit):
                self.assertNotEqual(self.launch(kit=kit).returncode, 0)
                self.assertFalse((self.d / 'opened').exists())

    def test_wrong_kit_persists(self):
        r = self.launch(kit='2,4,14')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('unverified', r.stderr)
        self.assertFalse(json.loads((self.human / 'games.jsonl').read_text())['kit_verified'])

    def test_old_delay(self):
        self.sidecar.write_text(self.sidecar.read_text().replace(': 0', ': 9'))
        self.assertIn('requires explicit', self.launch().stderr)
        self.assertFalse((self.d / 'opened').exists())

    def test_bridge_identity(self):
        manifest = dict(agent='a.bin', seat='1', files={'model': {'sha256': 'abcd'}})
        actor = dict(agent='a.bin', agent_id='policy:abcd', index=0, player=1,
                     policy_clock=dict(observation_delay_ticks=0, repeat=4))
        row = dict(agent='a.bin', agent_id='policy:abcd', agent_index=0, agent_player=1, agents=[actor])
        self.assertTrue(fixed_policy_verified(row, manifest))
        for change in (dict(agent='b.bin'), dict(agent_id='policy:0123'), dict(index=1),
                       dict(policy_clock=None), dict(policy_clock=dict(observation_delay_ticks=9, repeat=4))):
            self.assertFalse(fixed_policy_verified(dict(row, agents=[dict(actor, **change)]), manifest))
        self.assertIsNone(fixed_policy_verified(row, dict(manifest, seat=None)))

    def test_open_failure(self):
        self.assertEqual(self.launch('open').returncode, 5)
        self.assertFalse(list(self.human.glob('*-Player.log')))

    def test_mutation(self):
        self.assertIn('launch inputs changed', self.launch('drift').stderr)
        self.assertFalse((self.human / 'games.jsonl').exists())
        self.assertEqual(len(list(self.human.glob('.session-*.jsonl'))), 1)

    def test_archive_failure(self):
        r = self.launch('parse')
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('JSONDecodeError', r.stderr)

    def success(self, shadow):
        r = self.launch()
        self.assertEqual(r.returncode, 0, r.stderr)
        row = json.loads((self.human / 'games.jsonl').read_text())
        self.assertTrue(row['seat_verified'])
        self.assertIsNone(row['active_frames'])
        self.assertFalse(row['fixed_policy_verified'])  # fake open lacks policy identity and clock
        self.assertTrue(row['kit_verified'])
        self.assertEqual(row['kit_expected'], '16,28,14')
        self.assertEqual(row['library'], str(self.lib))
        self.assertEqual(row['library_sha256'], hashlib.sha256(b'shim\nsigned\n').hexdigest())
        self.assertEqual(row['shadow_library_sha256'], hashlib.sha256(b'sim\nsigned\n').hexdigest() if shadow else None)
        manifest = self.human / (row['session'] + '-launch.json')
        self.assertEqual(row['launch_manifest_sha256'], hashlib.sha256(manifest.read_bytes()).hexdigest())
        files = json.loads(manifest.read_text())['files']
        for k in ('game', 'library', 'assembly', 'sidecar', 'model'):
            self.assertEqual(files[k]['sha256'], row[('agent' if k == 'model' else k) + '_sha256'])
        self.assertFalse(list(self.human.glob('*-Player.log')))

    def test_signed_plugins(self):
        self.success(True)

    def test_missing_frames(self):
        self.env['BOPL_AGENT_FRAMES'] = '1'
        r = self.launch()
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((self.d / 'frames').exists())
        row = json.loads((self.human / 'games.jsonl').read_text())
        self.assertFalse(row['active_frames']['verified'])
        self.assertEqual(row['active_frames']['error'], 'missing stream')
        self.assertTrue(json.loads((self.human / (row['session'] + '-launch.json')).read_text())['frames'])

    def test_no_shadow(self):
        del self.env['BOPL_AGENT_SHADOW']
        self.success(False)


if __name__ == '__main__':
    unittest.main()
