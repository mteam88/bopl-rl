"""Post hoc accounting on verified QM01 only. No new gates or game execution."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / 'native/artifacts/rl'
R = 'f96e4220365105cbd7899e0c24f66bd4df80ecf754ebc7ceea2f6a860631d44a'


def sealed(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f'input changed: {path}')
    return data


def tally(rows):
    n = len(rows)
    won = sum(r['points'] == 1 for r in rows)
    lost = sum(r['points'] == 0 for r in rows)
    return dict(games=n, wins=won, losses=lost, draws=n-won-lost,
                score=mean(r['points'] for r in rows) if n else None,
                net_pp_all_starts=100*(won-lost)/(2*1488))


def report():
    receipt = json.loads(sealed(ART/'qm01/receipt.json', R))
    tables = json.loads(sealed(ROOT/'train/research/br_design/draws.json',
                               'e099bb937aefe07a8cca941fa652598c6a96f85aeded2f57fc3acffba73680a4'))
    maps = json.loads(sealed(ROOT/'native/data/map-sets.json',
                             '1276e85f6cf08acb97ae306311911ff54c5b3e2447fc2814deade9abd04cb282'))
    known = {}
    for seed in tables['seeds']:
        data = sealed(ART/f'br01/broad_{seed}/lineups.txt', tables['tables'][str(seed)]['sha256'])
        known[seed] = set()
        for line in data.decode().splitlines():
            ids = tuple(map(int, line.split(',')))
            if len(ids) != 6:
                raise ValueError('lineup width')
            known[seed].update((tuple(sorted(ids[:3])), tuple(sorted(ids[3:]))))

    rows = []
    for record in receipt['records']:
        row, game = record['row'], record['game']
        seed, level, seat = row['seed'], row['level'], row['seat']
        first, second = game['won']
        points = .5 if game['timeout'] or first == second else int(game['won'][seat])
        late = game['ticks'] >= 6960
        warn = bool(record['warnings'])
        rows.append(dict(seed=seed, pair=(seed, level), points=points,
                         phase='late' if late else 'opening' if game['ticks'] <= 600 else 'middle',
                         warned=warn, combined=0 if warn else .5 if late else points,
                         asymmetry=record['events'][0] != record['events'][1],
                         saturated=any(e == 48 for hist in record['events'] for _, e, _ in hist),
                         overlap=tuple(sorted(row['kits'][0])) in known[seed],
                         excluded_map=level in maps['heldout-13']))

    overall = tally(rows)
    if len(rows) != 1488 or overall['score'] != receipt['summary']['primary']['points']:
        raise ValueError('not QM01')
    warned = {r['pair'] for r in rows if r['warned']}
    cuts = {k: {str(v): tally([r for r in rows if r[k] == v]) for v in sorted({r[k] for r in rows})}
            for k in ('phase', 'overlap', 'excluded_map', 'warned')}
    return dict(receipt=R, overall=overall, cuts=cuts, warned_pairs=len(warned),
                unequal_histories=sum(r['asymmetry'] for r in rows),
                saturated_games=sum(r['saturated'] for r in rows),
                combined=mean(r['combined'] for r in rows),
                combined_by_seed={s: mean(r['combined'] for r in rows if r['seed'] == s) for s in known},
                leave_one_unit_out={s: mean(r['points'] for r in rows if r['seed'] != s) for s in known})


if __name__ == '__main__':
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))
