"""Reconstruct pilot rewards and audit the two specified development blocks."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

def near(x, y):
    assert abs(x-y) < 2e-6, (x, y)


def pilot():
    path = HERE/'pilot.json'
    print(path.name, sha256(path.read_bytes()).hexdigest())
    data = json.loads(path.read_bytes())
    for name, digest in data['inputs'].items():
        if sha256((ROOT/name).read_bytes()).hexdigest() != digest:
            print('Source changed since pilot:', name)
    c = Counter()
    assert [g['seed'] for g in data['games']] == list(range(81273000, 81273080))
    assert len({g['level'] for g in data['games']}) == 80
    for g in data['games']:
        c['games'] += 1
        c['decisions'] += g['n']
        c['timeout'] += g['timeout']
        c['both_won'] += sum(g['wins']) == 2
        c['overflow'] += g['overflow']
        vm = [0., 0.]
        assert sum(r['end'] for r in g['events']) == 1 and g['events'][-1]['end']
        assert g['events'][-1]['at'] == g['ticks']
        for r in g['events']:
            for i in (0, 1):
                ev = r['events']
                win = sum(g['wins']) == 1 and g['wins'][i] and not g['timeout']
                outcome = (1 if win else -1) if r['end'] else 0
                deaths = sum(e['subject'] == i+1 for e in ev)
                raw = sum(e['subject'] != i+1 and e['actor'] == i+1 for e in ev)
                extra = sum(e['subject'] != i+1 and not e['actor'] and e['creator'] == i+1 for e in ev)
                c['deaths'] += deaths
                c['raw'] += raw
                c['extra'] += extra
                c['early_raw'] += raw * (r['at'] < 3600)
                c['early_extra'] += extra * (r['at'] < 3600)
                assert raw+extra == r['credited'][i]
                expected = [outcome, (raw+extra)*.288, -deaths*.288]
                bonus = raw*1.2*max(0, 1-r['at']/3600)
                vm[i] += bonus
                for x, y in zip(r['components'][i], expected, strict=True):
                    near(x, y)
                near(r['rewards'][i], sum(expected)+bonus)
        for x,y in zip(vm,g['vm'],strict=True):
            near(x, y)
    print(dict(c))


def archive():
    c = Counter()
    pairs = defaultdict(list)
    for block in (12201,12202):
        stem = ROOT/f'native/artifacts/rl/zero_ab/base0-0_vs_parent-0_{block}'
        for suffix in ('.json', '.jsonl'):
            f = stem.with_suffix(suffix)
            print(f.name, sha256(f.read_bytes()).hexdigest())
        kw = json.loads(stem.with_suffix('.json').read_bytes())['kw']
        assert kw['pairs']==1000 and kw['delay_a']==kw['delay_b']==0
        for line in stem.with_suffix('.jsonl').read_bytes().splitlines():
            r = json.loads(line)
            pairs[block,r['pair']].append(r['side'])
            c['games'] += 1
            c[r['draw_kind'] or 'decided'] += 1
            c['multi_credit_games'] += max(r['credited']) > 1
            c['multi_with_29'] += max(r['credited']) > 1 and 29 in r['kits']
            for i, who in enumerate('ab'):
                cred = r['credited'][i]
                raw = r['deaths'][1-i]['opponent']
                extra = cred-raw
                assert extra in (0,1)
                c['credited'] += cred
                c['raw'] += raw
                c['extra'] += extra
                if extra:
                    seat = r['side'] ^ i
                    kit = r['kits'][3*seat:3*seat+3]
                    c['extra_with_10_or_11'] += bool({10,11}.intersection(kit))
                    c['extra_early'] += r['ticks']<3600
                    c['extra_bonus_floor'] += 1.2*max(0,1-r['ticks']/3600)
                c['winning_no_credit'] += r['outcome']==who and not cred
                c['seat_with_credit'] += cred>0
                c['nonwinning_with_credit'] += r['outcome']!=who and cred>0
                if cred>=6:
                    print({k:r[k] for k in ('seed','side','ticks','kits','outcome','credited','deaths')})
    assert len(pairs)==2000 and all(sorted(v)==[0,1] for v in pairs.values())
    print(dict(c))


if __name__=='__main__':
    pilot()
    archive()
