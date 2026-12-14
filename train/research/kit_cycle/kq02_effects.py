"""Prospective diagnostic contrasts only. Run after both KQ02 checks have passed."""
from collections import defaultdict
import json
import os
import sys

import numpy as np

import check_kq02 as c

PILOTS = (*c.REFS,'specialist')
PHASES = ('through_600','601_to_6959','from_6960')


def summarize(x):
    assert x.shape==(124,) and np.isfinite(x).all()
    return [float(x.mean()),float(1.96*x.std(ddof=1)/np.sqrt(len(x)))]


def button_profile(family,counts):
    # [map, seated start, order, decisions and three applied ability bits]
    rates = 100*counts[:,:,:,1:]/counts[:,:,:,:1]
    profile = {}
    for ability in c.KITS[family][0]:
        slots = []
        for slot in range(3):
            take = [i for i,kit in enumerate(c.ORDERS[family]) if kit[slot]==ability]
            assert len(take)==2
            per_map = rates[:,:,take,slot].mean((1,2))
            if slot==0:
                base = per_map
            slots.append(dict(slot=slot,games=2*124*counts.shape[1],
                              held=int(counts[:,:,take,slot+1].sum()),
                              decisions=int(counts[:,:,take,0].sum()),
                              mean_game_pct=summarize(per_map),
                              minus_slot0_pp=summarize(per_map-base)))
        profile[str(ability)] = slots
    return profile


def contrasts(batches):
    # Keep the actual ordered opponent triple, seat and rival fixed when
    # comparing all six orders. Each slot in the array must be filled once.
    data = defaultdict(dict)
    for family,arm,rival,rows in batches:
        if family not in c.KITS:
            continue
        pilot = PILOTS.index('specialist' if arm==family else arm)
        for row in rows:
            side = row['side']
            left,right = row['kits'][:3],row['kits'][3:]
            if side:
                left,right = right,left
            assert left==row['a_kit']
            order = c.ORDERS[family].index(tuple(left))
            key = (row['map'],row['seed'],side,rival,tuple(right))
            games = data[family]
            if key not in games:
                games[key] = np.full((len(PILOTS),6,7),np.nan)
            value = games[key][pilot,order]
            assert np.isnan(value).all()
            value[:] = 0
            phase = 0 if row['ticks']<=600 else 2 if row['ticks']>=6960 else 1
            value[phase] = {'a':50,'b':-50,'draw':0}[row['outcome']]
            b = row['behavior']
            n,buttons = b['decisions'],b['buttons_a']
            assert type(n) is int and n==(row['ticks']+3)//4 and n>0
            assert len(buttons)==4 and all(type(x) is int and 0<=x<=n for x in buttons)
            value[3:] = [n,*buttons[1:]]
    report = {}
    for family in c.KITS:
        games = data[family]
        assert len(games)==992
        profiles = {}
        for group in ('both','dc','r2'):
            starts = [k for k in games if group=='both' or k[3]==group]
            m = 8 if group=='both' else 4
            ids = [k[0] for k in starts]
            assert np.array_equal(np.bincount(ids),np.full(124,m))
            data_block = np.stack([games[k] for k in sorted(starts)]).reshape(124,m,len(PILOTS),6,7)
            assert np.isfinite(data_block).all()
            # [map, pilot, order, phase], in signed points around a draw.
            scores = data_block[...,:3].mean(1)
            per_order = scores.sum(-1)
            gap = per_order[:,:,1:].mean(2)-per_order[:,:,0]
            phase = scores.mean(2)
            profiles[group] = dict(starts=len(starts),games_per_actor=6*len(starts),actors={})
            for j,pilot in enumerate(PILOTS):
                out = dict(reordered_minus_original_pp=summarize(gap[:,j]))
                out['ability_buttons'] = button_profile(family,data_block[:,:,j,:,3:])
                for ref in ('founder','ordinary'):
                    i = PILOTS.index(ref)
                    by_phase = phase[:,j]-phase[:,i]
                    out[ref] = dict(relative_reorder_pp=summarize(gap[:,j]-gap[:,i]),
                                    total_pp=summarize(by_phase.sum(1)),
                                    phase_pp={key:summarize(by_phase[:,k]) for k,key in enumerate(PHASES)})
                profiles[group]['actors'][pilot] = out
        report[family] = profiles
    return report


def checked_contrasts(batches,score):
    report = contrasts(batches)
    for family,cells in report.items():
        for group,profile in cells.items():
            label = family if group=='both' else family+'/'+group
            for actor,effects in profile['actors'].items():
                ref = score['groups'][label][actor]
                assert ref['games']==profile['games_per_actor']
                for baseline in ('founder','ordinary'):
                    np.testing.assert_allclose(effects[baseline]['total_pp'],ref['minus_pp'][baseline],
                                               rtol=0,atol=1e-10)
    return report


def main(seal,pin,receipt_hash):
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('CPU only with assertions enabled')
    folder = c.ROOT/'kq02'
    assert c.sha(folder/'receipt.json')==receipt_hash
    plan,receipt = c.load(folder/'plan.json'),c.load(folder/'receipt.json')
    c.verify_plan(plan,receipt,seal,pin)
    batches = list(c.verify_batches(folder,plan,receipt))
    score = c.load(folder/'score.json')
    c.compare(score,c.reconstruct(batches))
    report = checked_contrasts(batches,score)
    assert c.sha(folder/'receipt.json')==receipt_hash
    return dict(seal=seal,pin=pin,receipt=receipt_hash,profiles=report)


if __name__=='__main__':
    print(json.dumps(main(*sys.argv[1:]),indent=2,allow_nan=False))
