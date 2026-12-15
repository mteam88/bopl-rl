"""Final KB18 split. Replay natural openings, query all ten input blocks offline."""
from itertools import permutations
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import kb18_fields as fields
from kb18_fields import L, ctx, h, history, k, need, prior, ready, study, torch

U = '74493766aaf3e9c44ac18a37569f9132db92c80a4788ed1218b9ae31bedc5263'
REPORT = 'fc43c591b74cc0e223d39fff340cb983f14946fdca510a5ff6bbff172d8dedc2'
DESIGN = 'bb9a9dfe0b13afe49d26a1a2eb3b44a3e65bb419d2893cbdc604e2e6f4a23588'
BLOCKS = ('geometry', 'entities', 'slimes', 'remaining')
CELLS = [t + world + j for t in (0,512) for world in (0,480) for j in range(32)]


def partition(x, y, kit, keep):
    tag, earlier = fields.partition(x, y, kit, keep)
    need((L.V4_TERRAIN_OFFSET, L.V4_SLIME_OFFSET) == (192,3420), 'layout')
    tag = tag.astype(np.uint16)
    world = tag == 32
    tag[tag == 64] = 512
    tag[world] = 256
    tag[:,192:492] = tag[:,4812:4836] = 32
    tag[:,1116:3420] = 64
    tag[:,3420:4764] = 128
    np.testing.assert_array_equal((tag >= 32) & (tag < 512), world)
    changed = np.zeros((len(x),4), bool)
    for b, count in enumerate((324,2304,1344,467)):
        take = tag[keep] == (32 << b)
        need((take.sum(1) == count).all(), 'coverage')
        changed[keep,b] = (take & (x[keep] != y[keep])).any(1)
    np.testing.assert_array_equal(changed.any(1), earlier[:,3])
    return tag, changed


def query(policy, frames, kit, keep):
    x, y = (f[0] for f in frames)
    tag, changed = partition(x, y, kit, keep)
    prob = np.zeros((len(x),1024,2))
    for frame in frames:
        need(frame[1][keep,256:272].bool().all(), 'legal')
    # Gray code changes only one block per query. Keep original batch positions.
    columns = {bit:np.nonzero((tag == bit) & keep[:,None] & (x != y))
               for bit in (1,2,4,8,16,32,64,128,256,512)}
    hybrid = x.copy()
    last = 0
    for step in range(1024):
        i = step ^ (step >> 1)
        if step:
            bit = last ^ i
            indices = columns[bit]
            hybrid[indices] = (y if i & bit else x)[indices]
        last = i
        _, mask, _, logits, updated = frames[(i >> 5) & 1]
        raw, state = policy.step_raw(torch.from_numpy(hybrid), frames[(i >> 1) & 1][2])
        if i in (0,1023):
            np.testing.assert_array_equal(hybrid[keep], (x if i == 0 else y)[keep])
            need(torch.equal(raw[keep], logits[keep]) and
                 torch.equal(state[:,keep], updated[:,keep]), 'natural outputs')
        prob[keep,i] = history.probabilities(policy, raw, mask, kit.index(28), keep)
    return prob, changed


def allocate(p):
    need(p.shape[1:] == (1024,2) and p.dtype == np.float64, 'probabilities')
    # Every column in base fixes all six outside blocks.
    base = np.r_[0:32,512:544]
    parts = np.zeros((len(p),64,4,2))
    for order in permutations(range(4)):
        src = base
        for j in order:
            dst = src | (32 << j)
            parts[:,:,j] += (p[:,dst]-p[:,src])/24
            src = dst
    np.testing.assert_allclose(parts.sum(2), p[:,base+480]-p[:,base], atol=1e-14, rtol=0)
    weights = np.array([(2,1,1,2)[i%4]*(3 if i//4 in (0,7) else 1) for i in range(32)])/72
    by_timer = np.einsum('ntibj,i->ntbj', parts.reshape(len(p),2,32,4,2), weights)
    signed = by_timer.mean(1)
    old, diff = fields.allocate(p[:,CELLS])
    for value, ref in [(by_timer[:,0],old-diff/2), (by_timer[:,1],old+diff/2), (signed,old)]:
        np.testing.assert_allclose(value.sum(1), ref[:,3], atol=1e-14, rtol=0)
    return signed


def summarize(levels, p, changed):
    signed = allocate(p)
    g = dict(n=len(p), maps=len(np.unique(levels)), changed=dict(zip(BLOCKS,changed.sum(0).tolist())))
    for j, event in enumerate(('beam_pp','any_pp')):
        cells = g[event] = {}
        for b, name in enumerate(BLOCKS):
            v = signed[:,b,j]
            vals = dict(signed=v, absolute=np.abs(v))
            if b:
                vals['geometry_minus'] = signed[:,0,j]-v
            cells[name] = {key:prior.display(prior.estimate(levels,x)) for key,x in vals.items()}
    return g


def check(p, changed, keep, ref):
    need(p.shape == (len(keep),1024,2) and p.dtype == np.float64 and not p[~keep].any(), 'shape')
    need(changed.shape == (len(keep),4) and changed.dtype == bool and not changed[~keep].any(), 'changes')
    need(((p >= 0) & (p <= 1.000001)).all() and (p[:,:,0] <= p[:,:,1]+1e-14).all(), 'mass')
    np.testing.assert_array_equal(p[:,CELLS], ref)
    for j in range(4):
        bit = 32 << j
        unused = p[keep & ~changed[:,j]]
        np.testing.assert_array_equal(unused, unused[:,np.arange(1024)^bit])


def pins(old, context, parent):
    plan, original, meta = fields.pins(old,context)
    path = study.HERE/'kb18_fields.json'
    need(h.sha(path) == REPORT and h.sha(parent/'complete.json') == U and
         h.sha(study.HERE/'KB18_WORLD.md') == DESIGN, 'input')
    ref, receipt = h.read(path), h.read(parent/'complete.json')
    need(ref == dict(**receipt, replay=U, groups=ref['groups']) and
         all(receipt[key] == v for key,v in meta.items()), 'parent provenance')
    stream = fields.batches(plan,old,context,original)
    need(fields.score(stream,parent,receipt['files'],original) == ref['groups'], 'fields')
    return plan, original, ref, dict(pin=ctx.P, seal=ctx.C, report=ctx.S, readiness=ctx.H, context=fields.J,
                                    fields=REPORT, parent=U, design=DESIGN, source=h.sha(Path(__file__)),
                                    bits=['actions','memory','own','players','clock',*BLOCKS,'timer'])


def batches(stream, parent, ref):
    for name, rival, kw, levels, kit, tape, times, _ in stream:
        need(h.sha(parent/name) == ref['files'][name], 'parent archive')
        with np.load(parent/name, allow_pickle=False) as f:
            np.testing.assert_array_equal(f['times'], times)
            p = f['prob']
        yield name, rival, kw, levels, kit, tape, times, p


def score(stream, folder, files):
    rows = []
    for name, rival, _, levels, _, _, times, ref in stream:
        need(h.sha(folder/name) == files[name], 'archive')
        with np.load(folder/name, allow_pickle=False) as f:
            np.testing.assert_array_equal(f['times'], times)
            p, changed = f['prob'], f['changed']
        keep = times >= 0
        check(p, changed, keep, ref)
        rows.append((rival, levels[keep], p[keep], changed[keep]))
    result = {}
    for label in ('all', *k.RIVALS):
        selected = [row[1:] for row in rows if label in ('all',row[0])]
        levels, p, changed = (np.concatenate(v) for v in zip(*selected,strict=True))
        result[label] = dict(assigned=248*len(selected), **summarize(levels,p,changed))
    return result


def main(mode, previous, context, parent, target, *args):
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT and Path(sys.prefix) == study.A/'venv'
         and not any(s.startswith('BOPL') for s in os.environ) and os.getenv('NVIDIA_TF32_OVERRIDE') == '0',
         'environment')
    k.guard()
    torch.set_float32_matmul_precision('highest')
    dirs = tuple(Path(p).resolve() for p in (previous,context,parent))
    folder = Path(target).resolve()
    need(Path('/tmp') in folder.parents and not set(dirs).intersection(folder.parents), 'fresh scratch')
    need(ready.audit.verify(ctx.P,ctx.C)['report'] == ctx.S, 'primary')
    inputs = pins(*dirs)
    plan, original, ref, provenance = inputs
    stream = batches(fields.batches(plan,*dirs[:2],original),dirs[2],ref)
    close = folder/'complete.json'
    if mode == 'replay' and not args:
        folder.mkdir(mode=0o700)
        with patch.multiple(fields, query=query, check=check):
            result = fields.replay(plan,stream,folder)
        k.guard()
        need(pins(*dirs) == inputs, 'drift')
        with close.open('x') as f:
            json.dump(dict(**provenance, **result), f, sort_keys=True)
        print(h.sha(close))
    else:
        need(mode == 'score' and len(args) == 1 and h.sha(close) == args[0], 'manifest')
        receipt = h.read(close)
        need(all(receipt[key] == val for key,val in provenance.items()) and
             len(receipt['files']) == 12 and receipt['live_packets'] == 417452 and receipt['analyzed'] == 486,
             'receipt')
        groups = score(stream,folder,receipt['files'])
        need(h.sha(close) == args[0] and pins(*dirs) == inputs, 'drift')
        print(json.dumps(dict(**receipt,replay=args[0],groups=groups), indent=2, allow_nan=False))


if __name__ == '__main__':
    main(*sys.argv[1:])
