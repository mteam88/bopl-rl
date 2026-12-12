"""D01: build identical D0 tasks, validate raw records and reproduce the score offline."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from response import run as rsp
from teacher_screen import screen as teacher
from transfer_panel.fixture import GENERAL, A, ROOT, gpu, lineups, require, schedule
from defense import score

FAMILY = 'close-brawl'
D = A/'defense01'
MIX = ROOT/'native/data/lineups-human-mix.txt'
BROAD = (A/'v5_h512_70b_elastic/v5_h512_70b_ema.bin', GENERAL)
BASE = teacher.MODELS['142b']
ARMS = ('w4', 's3', 'ordinary')
STEPS = 16_000 * rsp.BATCH
PHYSICAL = STEPS * 4 // 3
N = 124


def student(arm, seed):
    return D/f'{arm}_{seed}'/'train'


def endpoint(arm, seed):
    if arm == 'base':
        return BASE
    if arm in score.RESPONDERS:
        return rsp.directory(FAMILY, int(arm[1:]))/'train'/rsp.FINAL
    require(arm in ARMS and seed in score.SEEDS, 'unknown model')
    return student(arm, seed)/f'checkpoints/policy-{PHYSICAL:09d}.bin'


def scenarios():
    # All gate draws first; target streams independent of outcomes. No unordered
    # response training defender can recur. Within each attack kit also prevent
    # overlap between gate, seed blocks, and responders at test.
    kits = rsp.pins()['kits'][FAMILY]
    forbidden = {tuple(sorted(row[3:])) for s in rsp.SEEDS for row in rsp.lineups(FAMILY, s)}
    require(len(forbidden) == 512 and score.RESPONDERS == tuple(f'r{s}' for s in rsp.SEEDS), 'responses')
    seen = [set(forbidden) for _ in kits]
    authored = lineups(MIX)
    require(len(authored) == 21 and all(len(k) == 3 and set(k) <= set(rsp.IDS) for k in authored), 'mix')
    grid = [('gate', 0, 0, i) for i in range(16)]
    grid += [(p, seed, o, i) for seed in score.SEEDS for p in ('target', 'broad')
             for o in range(2) for i in range(4)]
    for index, (panel, seed, opp, block) in enumerate(grid):
        base = 472000000 + index*1000
        rng = random.Random(f'D01:{base}')
        left, right = [], []
        for _ in range(N):
            if panel == 'broad':
                if block < 2:
                    x, y = rng.choices(rsp.IDS, k=3), rng.choices(rsp.IDS, k=3)
                else:
                    x, y = rng.sample(authored, 2)
                    x, y = rng.sample(x, 3), rng.sample(y, 3)
            else:
                j = block % 4
                while True:
                    defender = rng.choices(rsp.IDS, k=3)
                    key = tuple(sorted(defender))
                    if key not in seen[j]:
                        seen[j].add(key)
                        break
                x, y = (kits[j], defender) if panel == 'gate' else (defender, kits[j])
            left.append(x)
            right.append(y)
        kw = dict(seed_base=base, pairs=N, maps=list(range(N)), swap_kits=False,
                  a_kits=left, b_kits=right, n_slots=2*N, n_threads=10, max_ticks=10800,
                  use_bf16=False, temp_a=[1.]*3, temp_b=[1.]*3, delay_a=0, delay_b=0)
        yield panel, seed, opp, block, kw


def blocks(mode):
    require(mode in ('gate', 'eval'), 'bad mode')
    for p, seed, opp, block, kw in scenarios():
        if (p == 'gate') != (mode == 'gate'):
            continue
        arms = score.RESPONDERS if p == 'gate' else ARMS
        rival = (BASE if p == 'gate' else BROAD[opp] if p == 'broad'
                 else endpoint(score.RESPONDERS[opp], 0))
        for arm in (*arms, 'base'):
            label = dict(panel=p, seed=seed, opp=opp, block=block, arm=arm)
            name = f'{p}_{seed}_{opp}_{block}_{arm}'
            yield name, label, endpoint(arm, seed), rival, kw


def fingerprint():
    h = sha256()
    counts = Counter()
    for p, seed, opp, block, kw in scenarios():
        rows, tasks = schedule(kw)
        h.update(rsp.canonical([p, seed, opp, block, kw, rows]))
        h.update(bytes(tasks))
        counts[p] += len(rows) * (3 if p == 'gate' else 4)
    require(counts == {'gate':11904, 'target':63488, 'broad':63488}, 'wrong game counts')
    return dict(games=dict(counts), schedule_sha256=h.hexdigest(),
                broad=[teacher.identify(p, 9)[0] for p in BROAD],
                actors={mode:[[name, str(a), str(b)] for name, _, a, b, _ in blocks(mode)]
                        for mode in ('gate','eval')})


def validated(data, a, b, kw):
    rows = [json.loads(line) for line in data.splitlines()]
    require(len(rows) == 2*N, 'incomplete batch')
    for row, task in zip(rows, schedule(kw)[0], strict=True):
        expected = dict(task, a=str(a.resolve()), b=str(b.resolve()), seed_base=kw['seed_base'])
        require(rsp.canonical({k:row[k] for k in expected}) == rsp.canonical(expected), 'task or actor drift')
        ticks, outcome, kind = row['ticks'], row['outcome'], row['draw_kind']
        require(type(ticks) is int and 0 < ticks <= 10800 and outcome in teacher.POINTS
                and (kind in ('timeout','both-dead','neither-won') if outcome == 'draw' else kind is None)
                and (kind == 'timeout') == (ticks == 10800), 'bad result')
    return rows


def compact(label, row):
    x, y = row['kits'][:3], row['kits'][3:]
    if row['side']:
        x, y = y, x
    fid = sha256(rsp.canonical([row['map'], row['seed'], x, y])).hexdigest()
    return dict(label, map=row['map'], seat=row['side'], fixture=fid, score=teacher.POINTS[row['outcome']],
                ticks=row['ticks'], timeout=row['draw_kind']=='timeout', sudden_death=row['ticks']>=6960)


def results(mode, folder, pin, models):
    """Score ONLY after exact raw task and receipt checks. Replays without a GPU."""
    records, deaths = {}, defaultdict(Counter)
    stream_hash = sha256()

    def rows():
        for name, label, a, b, kw in blocks(mode):
            data = (folder/f'{name}.jsonl').read_bytes()
            batch = validated(data, a, b, kw)
            records[name] = teacher.receipt(data, batch)
            for r in batch:
                # gpu_eval.c reorders telemetry to role, not physical seat.
                group = deaths[label['panel'] + '/' + label['arm']]
                group['games'] += 1
                for key in ('self','environment','opponent','other'):
                    group[key] += r['deaths'][0][key]
                item = compact(label, r)
                stream_hash.update(rsp.canonical(item))
                yield item
        require({p.stem for p in folder.glob('*.jsonl')} == set(records), 'extra batches')
        require((folder/'receipt.json').read_bytes() == rsp.canonical(dict(pin=pin, models=models, blocks=records)),
                'receipt drift')

    result = score.score(mode, rows())
    return dict(result, pin=pin, models=models, deaths=dict(deaths), scored_sha256=stream_hash.hexdigest())
