"""Post hoc geometry at observed KB07 release decisions. Original packets only."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

import kb07 as q
import kb07_follow as follow
from kb07_follow import audit, HISTORY


class Observe(q.Seat):
    def __init__(self,packet):
        super().__init__(packet=packet)
        self.values = np.full((150,248,3),np.nan)

    def act(self,obs,*args,**kwargs):
        layout = q.k.gpu.layout
        start = layout.V4_OPPONENT_OFFSET + layout.V4_SELF
        self.values[self.t] = obs.numpy()[:,[start,start+5,start+6]]*[64.,100.,100.]
        return super().act(obs,*args,**kwargs)


def rows(lib,plan,receipt):
    for name,_,rival,_,kw,encoded in plan['tasks']:
        q.k.guard()
        meta,native = q.k.native(kw,rival)
        assert q.k.r.sha256(bytes(native)).hexdigest()==encoded
        kit = kw['a_kits'][0]
        stem = name+'_base'
        raw = audit.read(q.OUT/(stem+'.npz'),receipt['batches'][stem],kit)
        pilot = Observe(raw['tape'][:,:,:3])
        enemy = q.Seat(packet=raw['tape'][:,:,3:6],pilot=False)
        replay = q.prev.play(lib,kw,rival,actors=[pilot,enemy],steps=150)
        assert np.array_equal(replay['tape'],raw['tape'][:150])
        assert np.array_equal(replay['active'],raw['active'])
        pilot.target[raw['tape'][:150,:,22]<0] = -1
        assert np.array_equal(pilot.target,raw['target'])
        assert np.array_equal(replay['ticks'],np.minimum(raw['ticks'],600))
        assert np.array_equal(replay['result'],np.where(raw['ticks']<=600,raw['result'],3))
        for j,t in enumerate(q.roots(raw,kit)):
            if t<0:
                continue
            n = (int(raw['ticks'][j])+3)//4
            game = dict(tape=raw['tape'][:n,j],active=raw['active'][:,j],target=raw['target'][:,j])
            reason,(history,_) = follow.classify(dict(base=game,kit=kit,root=t))
            assert reason=='edit' and pilot.target[t,j]>0
            hits = game['tape'][t:t+6,16].sum()
            yield meta[j]['map'],HISTORY.index(history),hits,*pilot.values[t,j]


def rates(grid):
    starts,hits = grid.transpose(2,0,1)
    keep = (starts>0).all(1)
    assert keep.any()
    weights = starts[keep].sum(1)
    raw = hits.sum(0)/starts.sum(0)*100
    common = np.average(hits[keep]/starts[keep],weights=weights,axis=0)*100
    return dict(raw=raw.tolist(),standardized=common.tolist(),raw_gap=float(raw[0]-raw[1]),
                standardized_gap=float(common[0]-common[1]),common_cells=int(keep.sum()),
                common_starts=starts[keep].sum(0).tolist(),common_hits=hits[keep].sum(0).tolist())


def analyze(records):
    data = np.array(list(records))
    assert np.isfinite(data).all() and data.shape[1]==6
    maps,history,hits = data[:,:3].astype(int).T
    distance,closing,tangent = data[:,3:].T
    assert (distance>=0).all() and (distance<=64).all() and (np.abs(data[:,4:])<=100).all()
    edges = np.quantile(distance,np.arange(1,10)/10)
    bins = 2*np.searchsorted(edges,distance,side='left')+(closing>0)
    cells = np.zeros((124,20,2,2),np.int64)
    np.add.at(cells,(maps,bins,history,0),1)
    np.add.at(cells,(maps,bins,history,1),hits)
    total = cells.sum(0)
    leave = [rates(total-x)['standardized_gap'] for x in cells]
    groups = {}
    for i,label in enumerate(HISTORY):
        keep = history==i
        groups[label] = dict(edits=int(keep.sum()),hits=int(hits[keep].sum()),
            closing=int((closing[keep]>0).sum()),
            quartiles={k:np.quantile(v[keep],[.25,.5,.75]).tolist()
                       for k,v in [('distance',distance),('closing',closing),('abs_tangent',abs(tangent))]})
    return dict(groups=groups,history_order=HISTORY,edges=edges.tolist(),cells=[
        dict(decile=1+i//2,approaching=bool(i%2),starts=x[:,0].tolist(),hits=x[:,1].tolist())
        for i,x in enumerate(total)],per_100=rates(total),leave_one_map_out_range=[min(leave),max(leave)])


def report(pin,seal):
    q.need(__debug__ and sys.dont_write_bytecode and Path.cwd()==q.h.ROOT and Path(sys.prefix)==q.A/'venv','python')
    q.need(not any(k.startswith('BOPL') for k in os.environ) and os.getenv('NVIDIA_TF32_OVERRIDE')=='0','env')
    q.k.guard()
    plan = q.spec()
    close = q.OUT/'complete.json'
    assert q.digest(plan)==pin and q.h.sha(close)==seal and q.h.read(q.OUT/'plan.json')==plan
    receipt = q.h.read(close)
    assert receipt['pin']==pin and q.h.sha(q.OUT/'report.json')==receipt['report']
    with TemporaryDirectory() as tmp:
        result = analyze(rows(q.k.library(Path(tmp)),plan,receipt))
    reference = q.HERE/'kb07_follow.json'
    assert q.h.sha(reference)=='df29a5d16b53a772d6584983a65981dec5ee855171845f1b9e11d1ebe5a642f7'
    for history,group in result['groups'].items():
        expected = q.h.read(reference)['groups']['all']['groups'][history]
        assert (group['edits'],group['hits'])==(expected['edits'],expected['base']['hits'])
    assert q.h.sha(close)==seal and q.spec()==plan
    return dict(pin=pin,seal=seal,source=q.h.sha(Path(__file__)),**result)


if __name__=='__main__':
    print(json.dumps(report(*sys.argv[1:]),indent=2,allow_nan=False))
