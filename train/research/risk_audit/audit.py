"""Reaggregate the closed RP01 receipts. No model or test features are loaded."""
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name, digest):
    raw = (HERE / name).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    return json.loads(raw)


def check(d, n_maps, slices):
    rows = d['games']
    maps = {r['level'] for r in rows}
    assert len(maps) == n_maps
    assert Counter((r['level'],r['seat'],r['track']) for r in rows) == Counter({
        (m,s,t): 4 for m in maps for s in (0,1) for t in ('generalist','stress')})
    for name,v in slices.items():
        sample = [r for r in rows if name in ('all','seat_'+str(r['seat']),'track_'+r['track'])]
        sums = Counter()
        for r in sample:
            assert 0 <= r['triggered_actionable'] <= min(r['overrides'],r['actionable'])
            assert 0 <= r['hit6'] <= 6*r['triggered_actionable']
            assert 0 <= r['uniform6'] <= 6*r['triggered_actionable']
            assert r['utility6'] == 2*r['hit6']-6*r['overrides']
            assert r['advantage6'] == 2*(r['hit6']-r['uniform6'])
            sums.update({k:x for k,x in r.items() if isinstance(x,int)})
        for k in ('decisions','actionable','overrides','overflow','triggered_actionable'):
            assert sums[k] == v[k]
        assert v['games'] == len(sample) and v['abstain_games'] == sum(not r['overrides'] for r in sample)
        assert v['overflow_games'] == sum(r['overflow']>0 for r in sample)
        assert v['base_rate'] == sums['actionable']/sums['decisions']
        for k in ('utility','advantage'):
            assert abs(v[k+'_per_game']-sums[k+'6']/(6*len(sample))) < 1e-12
    return maps


def main():
    if not __debug__:
        raise RuntimeError('enable assertions')
    freeze = '0dae1e77e2ca799921d4533f064dda0593e5fe7fd99991975ea7de42c6418fa2'
    fit = read('freeze.json', freeze)
    test = read('report.json','b563e4ce38d9aa1f2d8e5011f50f382efab4ce6753b6cd600a75039966b88a2d')
    assert test['freeze'] == freeze and test['pin'] == fit['pin'] and test['seal'] == fit['seal']
    assert test['threshold'] == fit['threshold'] == 0.9999392032623291
    cal_maps = check(fit,20,fit['calibration'])
    assert cal_maps.isdisjoint(check(test,24,test['metrics']))
    assert sum(g['overrides'] for g in fit['games']) == 1
    assert all(g['overrides']==g['utility6']==g['advantage6']==0 for g in test['games'])
    # Every possible resampling of test maps therefore has both contrasts exactly zero.
    assert test['gate'] == dict(utility_ci=[0,0], advantage_ci=[0,0], advantage_confirmatory=False,
                                tracks_positive=False, earns_on_policy_test=False)
    print('RP01 closed: 320 calibration, 384 test; all 24 test maps abstained. No advance.')


if __name__ == '__main__':
    main()
