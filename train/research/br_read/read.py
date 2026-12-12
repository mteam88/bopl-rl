"""Descriptive timing and table-overlap accounting for the closed Step 0 screen."""
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import os
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from broad_screen import run as br
from broad_screen.run import f, canonical, require, read
from dc_read.read import parts, FIELDS

PIN = '0fbc59b733772092a05581f0e4cdd20dec7a5ae501ca1c5eb758ecb85b5e5f7c'


def describe(records, ref):
    table = f.dc._tables()
    left = {tuple(sorted(r[:3])) for r in table}
    right = {tuple(sorted(r[3:])) for r in table}
    groups = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(set)
    stream = sha256()
    for r,x,y in records:
        stream.update(canonical(r))
        tags = ['all', r['rival'], 'random' if r['block'] < 6 else 'authored',
                f"{r['rival']}/{'random' if r['block'] < 6 else 'authored'}"]
        overlap = tuple(sorted(x)) in left or tuple(sorted(y)) in right
        tags.append('role_overlap' if overlap else 'no_role_overlap')
        for tag in tags:
            counts[tag].add(r['fixture'])
            groups[tag][r['pilot']].append(parts(r['score'],r['ticks']))
    require(stream.hexdigest() == ref['scored_sha256'], 'stream drift')
    out = {}
    for tag, by_actor in groups.items():
        worlds = len(counts[tag])
        require(set(by_actor)==set(f.PILOTS) and all(len(v)==worlds*(2 if tag.startswith(('k2','r2')) else 4)
                                                     for v in by_actor.values()), 'coverage')
        def values(k):
            return [mean(map(Fraction, field)) for field in zip(*by_actor[k], strict=True)]
        delta = [mean((a,b)) - c for a,b,c in zip(*(values(k) for k in (*f.dc.s.G,'base')),strict=True)]
        require(delta[0] == sum(delta[1:4]) and delta[1] == (delta[4]-delta[5])/2, 'time accounting')
        if tag in ref['differences']:
            require(float(delta[0]) == ref['differences'][tag]['score'], 'official mismatch')
        out[tag] = dict(worlds=worlds, **dict(zip(FIELDS, map(float,delta),strict=True)))
    return out


def records():
    for name, i, a, b, kw in f.batches():
        data = (br.OUT/f'{name}.jsonl').read_bytes()
        for game in f.dc.p.validated(data, f.PATHS[a], f.PATHS[b], kw):
            r = f.dc.p.compact(dict(block=i, pilot=a, rival=b), game)
            x, y = game['kits'][:3], game['kits'][3:]
            yield (r,y,x) if r['seat'] else (r,x,y)


if __name__ == '__main__':
    require(os.getenv('CUDA_VISIBLE_DEVICES') == '' and os.getenv('NVIDIA_TF32_OVERRIDE') == '0'
            and not any(k.startswith('BOPL') for k in os.environ), 'CPU only')
    path = br.OUT/'summary.json'
    require(path.is_file(), 'Step 0 not closed')
    spec = br.freeze()
    require(br.ev.checksum(spec)==PIN, 'wrong pin')
    summary = br.reconstruct(dict(spec=spec,pin=PIN,parity=read(br.OUT/'plan.json')['parity']),br.OUT)
    require(canonical(summary)==path.read_bytes(), 'summary drift')
    print(canonical(dict(scored_sha256=summary['scored_sha256'],groups=describe(records(),summary))).decode(),end='')
