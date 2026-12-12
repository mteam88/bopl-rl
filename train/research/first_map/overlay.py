"""Offline seat-probe source adapter and first-tick scene witness. No launcher."""
import json
import os
from pathlib import Path
import re
import stat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GAME = ROOT / 'game'
SELECT = 'GameSession.Init();\n\t\tSceneManager.LoadScene("Level1");'
LOAD = SELECT.replace('SceneManager.', 'if (!FirstMap.TryLoad(list)) SceneManager.')
TICK = 'public static void Tick() {\n        ++ticks;'
OBSERVE = TICK + '\n        if (ticks == 1) FirstMap.Observe();'


def catalogue():
    rows = json.loads((ROOT / 'native/data/map-set.json').read_text())['maps']
    settings = (GAME / 'ProjectSettings/EditorBuildSettings.asset').read_text()
    scenes = re.findall(r'^  - enabled: 1\n    path: (.+)$', settings, re.M)
    if len(rows) != 124 or len(scenes) != 130:
        raise ValueError('scene count drift')
    for i, row in enumerate(rows):
        if (type(row['rl']) is not int or type(row['level']) is not int or
                (row['rl'], row['level'], row['scene']) != (i, i, scenes[6 + i])):
            raise ValueError('identity-124 catalogue or scene order drift')
    return rows


def selection(rl):
    if type(rl) is not int or not 0 <= rl < 124:
        raise ValueError('expected one canonical RL ID')
    return catalogue()[rl]


def verify(log, rl, *, applied=True, bag=None, opt=None):
    row = selection(rl)
    level = row['level']
    if applied:
        bag, opt = str(level), '1'
    expected = (f'FIRST_MAP tick=1 applied={applied} level={level} '
                f'build={6 + level} scene={Path(row["scene"]).stem} path={row["scene"]} '
                f'opt={opt or "unset"} bag={bag or "unset"} forced=False')
    if type(applied) is not bool or [s for s in log.splitlines() if re.search(r'\bFIRST_MAP', s)] != [expected]:
        raise ValueError('missing, duplicate or wrong first-map witness')


def adapt_sources(tmp, sources):
    """seat_runtime.build(..., frames=True, adapt_sources=adapt_sources). Never overwrite a source."""
    catalogue()
    tmp = Path(tmp).resolve()
    if tmp.parent != Path('/tmp').resolve() or tmp.stat().st_uid != os.getuid() or stat.S_IMODE(tmp.stat().st_mode) != 0o700:
        raise ValueError('expected private /tmp directory')
    select = tmp / 'CharacterSelectHandler.cs'
    probe = tmp / 'SeatProbe.cs'
    if [p for p in sources if p.name == select.name] != [select] or any(p.name in (probe.name, 'FirstMap.cs') for p in sources):
        raise ValueError('unexpected seat probe source list')
    replacements = []
    for src, old, new in ((select, SELECT, LOAD), (probe, TICK, OBSERVE)):
        text = src.read_text()
        if (text.count(old) != 1 or 'FirstMap.' in text or
                (src == select and text.count('SceneManager.LoadScene("Level1")') != 1)):
            raise ValueError(f'unexpected source: {src.name}')
        dst = tmp / ('FirstMap_' + src.name)
        with dst.open('x') as out:
            out.write(text.replace(old, new))
        replacements.append(dst)
    sources[sources.index(select)] = replacements[0]
    return [replacements[1], HERE / 'FirstMap.cs']


# Q32 teamSpawns[0:2] in the two authored scenes. Independent of the reported map ID.
SPAWNS = {0: ((-61756071936, 38011211776), (54642130944, 37189267456)),
          3: ((-60911124480, 87661985792), (57800482816, 84529381376))}


def verify_leg(log, *, treatment):
    """Require the same singleton bag even on the unmodified first-load control."""
    if type(treatment) is not bool:
        raise ValueError('expected explicit treatment flag')
    level = 3 if treatment else 0
    verify(log, level, applied=treatment, bag='3')
    lines = [s for s in log.splitlines() if 'SPAWNLOG' in s]
    if len(lines) != 2:
        raise ValueError('expected two spawn records')
    for i, (line, coords) in enumerate(zip(lines, SPAWNS[level], strict=True)):
        m = re.fullmatch(rf'SPAWNLOG P{i+1} team {1+4*i} spawn#{i} at \(([^,]+),([^,)]+)\)', line)
        if not m or not all(abs(float(s) - q/2**32) <= 1e-5 for s,q in zip(m.groups(), coords, strict=True)):
            raise ValueError('spawn geometry drift')
