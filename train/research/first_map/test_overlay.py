"""Roslyn harness with synthetic Unity types, not a player build or launch."""
import ast
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

import overlay as o

SCRIPTS = o.GAME / 'Assets/Scripts/Assembly-CSharp'
PROBE = o.HERE.parent / 'seat_runtime/SeatProbe.cs'


class Test(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir='/tmp')
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        for src in (SCRIPTS / 'CharacterSelectHandler.cs', PROBE):
            shutil.copyfile(src, self.tmp / src.name)
        self.sources = [self.tmp / 'CharacterSelectHandler.cs']

    def test_catalogue(self):
        self.assertEqual(o.selection(3)['scene'], 'Assets/Scenes/FFA/Level4.unity')
        for bad in (-1, 124, True, 3., '3', '3,4', None):
            with self.assertRaises(ValueError):
                o.selection(bad)

    def test_source_drift(self):
        self.sources[0].write_text(o.SELECT * 2)
        with self.assertRaises(ValueError):
            o.adapt_sources(self.tmp, self.sources)

    def test_source_isolation(self):
        with self.assertRaises(ValueError):
            o.adapt_sources(self.tmp, [SCRIPTS / 'CharacterSelectHandler.cs'])
        select = self.sources[0]
        probe, helper = o.adapt_sources(self.tmp, self.sources)
        self.assertEqual(select.read_bytes(), (SCRIPTS / select.name).read_bytes())
        self.assertEqual((self.tmp / PROBE.name).read_bytes(), PROBE.read_bytes())
        self.assertEqual(self.sources[0].read_text().replace(o.LOAD, o.SELECT), select.read_text())
        self.assertEqual(probe.read_text().replace(o.OBSERVE, o.TICK), PROBE.read_text())
        self.assertEqual(helper, o.HERE / 'FirstMap.cs')
        with self.assertRaises(FileExistsError):
            o.adapt_sources(self.tmp, [select])

    def test_witness(self):
        line = 'FIRST_MAP tick=1 applied=True level=3 build=9 scene=Level4 path=Assets/Scenes/FFA/Level4.unity opt=1 bag=3 forced=False'
        o.verify('boot\n' + line + '\nmore', 3)
        for bad in ('', line + '\n' + line, line + '\nFIRST_MAP', line + '\n  ' + line, line.replace('True', 'False'),
                    line.replace('=9', '=6'), line.replace('=3', '=0'), line.replace('Level4', 'Level1'),
                    line.replace('tick=1','tick=2'), line.replace('FFA','Other'), line.replace('bag=3','bag=2'),
                    line.replace('forced=False','forced=True'), line.replace('opt=1','opt=unset')):
            with self.assertRaises(ValueError):
                o.verify(bad, 3)

    def test_leg(self):
        logs = []
        for level, coords in o.SPAWNS.items():
            path = o.selection(level)['scene']
            scene = (o.GAME / path).read_text().split('  teamSpawns:\n')
            self.assertEqual(len(scene), 2)
            raw = re.findall(r'm_rawValue: (-?\d+)', scene[1])[:4]
            self.assertEqual(list(map(int, raw)), [n for pair in coords for n in pair])
            witness = (f'FIRST_MAP tick=1 applied={bool(level)} level={level} build={6+level} '
                       f'scene={Path(path).stem} path={path} opt={1 if level else "unset"} bag=3 forced=False')
            spawns = [f'SPAWNLOG P{i+1} team {1+4*i} spawn#{i} at ({x/2**32:.7g},{y/2**32:.7g})'
                      for i,(x,y) in enumerate(coords)]
            log = '\n'.join([witness, *spawns])
            logs.append((witness, spawns))
            o.verify_leg(log, treatment=bool(level))
            for bad in (log.replace('bag=3','bag=unset'), log.replace('team 5','team 1'),
                        log.replace('(-14.', '(-13.'), log+'\nSPAWNLOG', log.replace(spawns[0], '')):
                with self.assertRaises(ValueError):
                    o.verify_leg(bad, treatment=bool(level))
        with self.assertRaisesRegex(ValueError, 'geometry'):
            o.verify_leg('\n'.join([logs[1][0], *logs[0][1]]), treatment=True)

    def test_frames_hook(self):
        # Read the real frame patch literals without importing the runtime or starting a build.
        tree = ast.parse(PROBE.with_name('probe.py').read_text())
        frame, = (n for n in ast.walk(tree) if isinstance(n, ast.If) and ast.unparse(n.test) == 'frames'
                  and isinstance(n.body[0], ast.Expr) and ast.unparse(n.body[0]).startswith('patch(probe,'))
        text = PROBE.read_text()
        for old, new in ast.literal_eval(frame.body[0].value.args[2]):
            self.assertEqual(text.count(old), 1)
            text = text.replace(old, new)
        (self.tmp / PROBE.name).write_text(text)
        probe, _ = o.adapt_sources(self.tmp, self.sources)
        self.assertIn('++resultFrames >= 3', probe.read_text())
        self.assertIn('PROBE_ABORT', probe.read_text())
        self.assertEqual(probe.read_text().replace(o.OBSERVE, o.TICK), text)

    def test_extracted_csharp(self):
        probe, helper = o.adapt_sources(self.tmp, self.sources)
        select = self.sources[0].read_text().split('RlAgent.AddPlayers(list, ref num, playerColors, abilityIcons);')[1]
        select = select.split('if (!WinnerTriangleCanvas.')[0]
        tick = probe.read_text().split('public static void Tick() {')[1].split('if (ticks != 215')[0]
        harness = (o.HERE / 'TestHarness.cs').read_text().replace('// INSERT SELECT', select).replace(
            '// INSERT TICK', 'public static void Tick() {' + tick + '}')
        tmp = self.tmp
        (tmp / 'Test.cs').write_text(harness)
        for name in ('GameSession.cs', 'GameLobby.cs'):
            shutil.copyfile(SCRIPTS / name, tmp / name)
        settings = (o.GAME / 'ProjectSettings/EditorBuildSettings.asset').read_text()
        scenes = re.findall(r'^  - enabled: 1\n    path: (.+)$', settings, re.M)
        (tmp / 'paths').write_text('\n'.join(scenes))
        (tmp / 'scenes').write_text('\n'.join(Path(scene).stem for scene in scenes))
        env = dict(os.environ, DOTNET_CLI_TELEMETRY_OPTOUT='1', DOTNET_PROCESSOR_COUNT='1',
                   DOTNET_CLI_HOME=str(tmp), DOTNET_NOLOGO='1', DOTNET_EnableDiagnostics='0')
        sdk = subprocess.check_output(['dotnet', '--list-sdks'], env=env, text=True).splitlines()[-1]
        version, path = sdk.rstrip(']').split(' [')
        csc = Path(path) / version / 'Roslyn/bincore/csc.dll'
        packs = Path(path).parent / 'packs/Microsoft.NETCore.App.Ref'
        refs = sorted(packs.glob('8.*/ref/net8.0'))[-1]
        config = {'runtimeOptions': {'framework': {'name': 'Microsoft.NETCore.App', 'version': '8.0.0'}}}
        (tmp / 'Test.runtimeconfig.json').write_text(json.dumps(config))
        subprocess.run(['dotnet', csc, '-nologo', '-noconfig', '-nostdlib+', '-parallel-', '-langversion:9.0',
                        '-out:Test.dll', *('-r:' + str(p) for p in refs.glob('*.dll')), 'GameSession.cs',
                        'GameLobby.cs', 'Test.cs', helper], cwd=tmp, env=env, timeout=30, check=True)
        lines = subprocess.check_output(['dotnet', 'Test.dll'], cwd=tmp, env=env, timeout=15, text=True).splitlines()
        self.assertEqual(len(lines), 129)
        for i, line in enumerate(lines[:124]):
            o.verify(line, i)
        for line, bag, opt in zip(lines[124:], ('3','3,4',None,'3','3'), (None,None,None,'1','1'), strict=True):
            o.verify(line, 0, applied=False, bag=bag, opt=opt)


if __name__ == '__main__':
    unittest.main()
