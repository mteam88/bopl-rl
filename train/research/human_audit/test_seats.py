"""CPU-only: exercise the production seat helper and archiver without launching Unity."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[3]
TOOLS = ROOT / 'Tools'
MANAGED = ROOT / 'game/Builds/Linux/BoplBattle_Data/Managed'


class Seats(unittest.TestCase):
    @unittest.skipUnless(shutil.which('dotnet'), 'requires .NET 8 SDK')
    def test_duels(self):
        with TemporaryDirectory() as td:
            d = Path(td)
            shutil.copy2(ROOT / 'bridge/RlDuelSeats.cs', d)
            (d / 'Test.csproj').write_text('''<Project Sdk="Microsoft.NET.Sdk">
<PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net8.0</TargetFramework>
<NuGetAudit>false</NuGetAudit></PropertyGroup></Project>''')
            (d / 'Program.cs').write_text('''
using System;
using System.Collections.Generic;
class Player { public int Id, Team; public bool IsAgent; }
class Test {
    static void Check(bool ok) { if (!ok) throw new Exception("seat invariant"); }
    static void Main() {
        var s = new RlDuelSeats(1234);
        var h = new Player {Id=1, Team=1};
        var players = new List<Player>{h};
        Check(s.Plan(null,players,1,4)==0 && s.Plan("bad",players,1,4)==0);
        Check(s.Plan("1",players,1,1)==0 && s.Plan("2",players,2,4)==0);
        Check(s.Plan("random",new List<Player>{h,h},1,4)==0);
        Check(s.Plan("1",players,1,4)==1 && s.Plan("2",players,1,4)==2);
        Check(s.Matches==0 && players.Count==1 && h.Id==1 && h.Team==1);
        var replicate = new RlDuelSeats(1234);
        var firsts = new HashSet<int>(); int last=0;
        for (int i=0; i<100; i++) {
            var human = new Player {Id=1, Team=i%4<2 ? 1 : 5};
            var bot = new Player {Id=2, Team=3, IsAgent=true};
            var roster = new List<Player>{human};
            int seat = s.Plan("random",roster,1,bot.Team);
            Check(seat==s.Plan("random",roster,1,bot.Team)); // retry before open
            Check(seat==replicate.Plan("random",roster,1,bot.Team));
            replicate.Insert(new List<Player>{new Player{Id=1,Team=1}}, new Player{Id=2,Team=3,IsAgent=true}, seat);
            if (i%2==0) firsts.Add(seat); else Check(seat+last==3);
            last=seat;
            s.Insert(roster,bot,seat);
            Check(roster[seat-1]==bot && roster[2-seat]==human && s.Matches==i+1);
            Check(roster[0].Id==1 && roster[1].Id==2 && roster[0].Team<roster[1].Team);
            Check(roster[0].Team+roster[1].Team==(i%4<2 ? 4 : 8));
        }
        Check(firsts.Count==2);
    }
}''')
            subprocess.run(['dotnet', 'run'], cwd=d, check=True,
                           env=dict(os.environ, DOTNET_CLI_TELEMETRY_OPTOUT='1'))

    @unittest.skipUnless(shutil.which('dotnet') and MANAGED.is_dir(), 'requires .NET SDK + local Unity references')
    def test_game_compile(self):
        # Compile production sources, not old Assembly-CSharp.dll, to a temporary
        # directory. No Unity editor, binary deployment or game process.
        sdk = subprocess.check_output(['dotnet', '--list-sdks'], text=True).splitlines()[-1]
        version, path = sdk.split(' [')
        compiler = Path(path.rstrip(']')) / version / 'Roslyn/bincore/csc.dll'
        references = ['-r:' + str(p) for p in MANAGED.glob('*.dll') if p.name != 'Assembly-CSharp.dll']
        sources = list((ROOT / 'game/Assets/Scripts/Assembly-CSharp').rglob('*.cs')) + list((ROOT / 'bridge').glob('*.cs'))
        with TemporaryDirectory() as td:
            subprocess.run(['dotnet', compiler, '-noconfig', '-nostdlib+', '-target:library', '-unsafe+',
                            '-langversion:9.0', '-warn:0', '-out:Assembly-CSharp.dll', *references, *sources],
                           cwd=td, check=True)

    def test_bad_launch_args(self):
        for name in ('play-vs-agent.sh', 'play-vs-agent-mac.sh'):
            script = TOOLS / name
            subprocess.run(['bash', '-n', script], check=True)
            result = subprocess.run(['bash', script, '--seat', 'bad'], capture_output=True, text=True,
                                    env=dict(os.environ, BOPL_APP='/nonexistent', BOPL_BUILD='/nonexistent'))
            self.assertEqual(result.returncode, 2)
            self.assertIn('--seat must be', result.stderr)

    def test_archive(self):
        with TemporaryDirectory() as td:
            d = Path(td)
            results, out, player_log = d / '.session-abc.jsonl', d / 'out', d / 'Player.log'
            player_log.write_text('start')
            model = d / 'policy.bin'
            model.write_bytes(b'weights')
            model.with_suffix('.bin.json').write_bytes(b'sidecar')
            game = d / 'Contents/MacOS/BoplBattle'
            assembly = d / 'Contents/Resources/Data/Managed/Assembly-CSharp.dll'
            assembly.parent.mkdir(parents=True)
            assembly.write_bytes(b'assembly')
            def run(*args):
                return subprocess.run([sys.executable, TOOLS / 'play_vs_agent_results.py', results,
                                       '--game', game, '--library', d / 'lib', '--out', out,
                                       '--player-log', player_log, *args], check=True, capture_output=True, text=True)
            run('--seat', 'random')  # no terminal rows
            self.assertEqual((out / 'abc-Player.log').read_text(), 'start')
            rows = []
            for seat in (1, 2):
                roster = [{'id': i, 'team': i + 1, 'agent': i == seat} for i in (1, 2)]
                rows.append(dict(players=roster, agent=str(model), bots=1, agent_index=seat-1, agent_player=seat,
                                 seat_request='random', duel_match=seat, duel_seat=seat, winner=1,
                                 round=seat, level=1, timing={'frames': 10}, hitstop_clock='frozen', shadow='ended',
                                 agents=[{'policy_clock': {'observation_delay_ticks': 0, 'repeat': 4}}]))
            rows += [dict(rows[0], round=3, seat_request=None), # old build
                     dict(rows[0], round=4, players=[dict(p, team=4-p['id']) for p in rows[0]['players']]),
                     dict(rows[0], round=5, agent_index=1)]
            results.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            self.assertEqual(run('--seat', 'random').stderr.count('unverified'), 3)
            games = list(map(json.loads, (out / 'games.jsonl').read_text().splitlines()))
            self.assertEqual([g['seat_verified'] for g in games], [True, True, False, False, False])
            self.assertEqual([(g['side'], g['outcome']) for g in games[:2]], [(1, 'b'), (0, 'a')])
            for k in ('timing', 'hitstop_clock', 'shadow', 'agents', 'duel_match'):
                self.assertEqual(games[0][k], rows[0][k])
            self.assertEqual(games[0]['assembly_sha256'], hashlib.sha256(b'assembly').hexdigest())
            self.assertEqual(games[0]['sidecar_sha256'], hashlib.sha256(b'sidecar').hexdigest())
            results.write_text(json.dumps(dict(rows[1], seat_request=None)))
            run()
            self.assertIsNone(json.loads((out / 'games.jsonl').read_text().splitlines()[-1])['seat_verified'])


if __name__ == '__main__':
    unittest.main()
