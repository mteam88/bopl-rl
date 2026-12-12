"""RP01: one retained-row fit, calibration freeze, then one sealed dense test."""
from argparse import ArgumentParser
from collections import Counter
import io
import json
import math
import resource
import time

import numpy as np
import torch

import extract as e
from student import Student, cutoff, credits

TRACKS = ('generalist', 'stress')
FIT = e.OUT/'fit'
RESULT = e.OUT/'result'


def write(path, obj):
    raw = e.encoded(obj)
    with path.open('xb') as fd:
        fd.write(raw)
    return e.digest(raw)


def panel(split, pin, seal):
    expected = Counter({(m,t,s):4 for m,k in e.SPLIT.items() if k == split
                        for t in TRACKS for s in (0,1)})
    for meta, x, y in e.read_split(split, pin, seal):
        expected[meta[:3]] -= 1
        assert expected[meta[:3]] >= 0
        yield meta, tuple(torch.from_numpy(v) for v in (*x,*y))
    assert not any(expected.values())


def train(rows):
    # Keep the original row sampling distribution; no per-case reweighting.
    ctx, menu, kind, scores = (torch.cat(v) for v in zip(*(data for _,data in rows)))
    counts = torch.bincount(kind.long(), minlength=3).tolist()
    assert min(counts) > 0
    torch.manual_seed(e.SEED + 1)
    model = Student(ctx, e.THIN)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01, foreach=False)
    for _ in range(10):
        e.guard()
        for batch in torch.randperm(len(ctx)).split(256):
            opt.zero_grad(set_to_none=True)
            loss = model.loss(ctx[batch], menu[batch], kind[batch], scores[batch])
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite loss')
            loss.backward()
            opt.step()
    assert all(torch.isfinite(x).all() for x in model.state_dict().values())
    return model.eval(), counts


@torch.inference_mode()
def predict(model, rows, threshold=None):
    # Dense cal needs preferences at every cutoff. Test scores only triggered menus.
    result = []
    for meta, (ctx, menu, kind, scores) in rows:
        start = time.perf_counter_ns()
        logits, z = model.gate(ctx, menu[:,0])
        risk = model.risk(logits)
        choose = torch.ones_like(risk, dtype=torch.bool) if threshold is None else risk >= threshold
        rank = model.preference(z[choose], menu[choose,1:]) if choose.any() else None
        elapsed = time.perf_counter_ns()-start
        if not torch.isfinite(risk).all() or (rank is not None and not torch.isfinite(rank).all()):
            raise FloatingPointError('nonfinite prediction')
        h, u = torch.zeros_like(risk), torch.zeros_like(risk)
        if rank is not None:
            h[choose], u[choose] = credits(kind[choose], scores[choose], rank)
        result.append((meta, risk, kind==2, h, u, elapsed))
    return result


def grouped_ap(risk, positive):
    # Noninterpolated AP; all decisions at the same confidence enter together.
    total = positive.sum()
    if not total:
        return None
    order = np.argsort(-risk, kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(risk[order])), len(order)-1]
    tp = np.cumsum(positive[order])[ends]
    return float((np.diff(tp, prepend=0) * tp / (ends+1)).sum()/total)


def per_game(predictions, threshold):
    rows = []
    for (level,track,seat,overflow), risk, positive, h, u, elapsed in predictions:
        take = risk >= threshold
        n = int(take.sum())
        # Exact arithmetic in sixths handles every possible tie over three alternatives.
        hit6 = int((6*h[take]).round().long().sum())
        uniform6 = int((6*u[take]).round().long().sum())
        rows.append(dict(level=level, track=track, seat=seat, overflow=overflow,
                         decisions=len(risk), actionable=int(positive.sum()), overrides=n,
                         triggered_actionable=int((positive & take).sum()), hit6=hit6, uniform6=uniform6,
                         utility6=2*hit6-6*n, advantage6=2*(hit6-uniform6), batch_ns=elapsed))
    return rows


def summarize(rows, predictions):
    def total(field):
        return sum(g[field] for g in rows)
    def ratio(a,b):
        return a/b if b else None
    games, n, cases = len(rows), total('decisions'), total('actionable')
    k, tp, hits = total('overrides'), total('triggered_actionable'), total('hit6')/6
    risk = torch.cat([p[1] for p in predictions]).numpy()
    positives = torch.cat([p[2] for p in predictions]).numpy()
    assert n == len(risk) and cases == int(positives.sum())
    return dict(games=games, decisions=n, actionable=cases, base_rate=cases/n, ap=grouped_ap(risk, positives),
                overrides=k, triggered_actionable=tp, expected_best_hits=hits, uniform_hits=total('uniform6')/6,
                precision=ratio(tp,k), recall=ratio(tp,cases), best_precision=ratio(hits,k),
                best_recall=ratio(hits,cases), overrides_per_game=k/games, fp_per_game=(k-tp)/games,
                abstain_games=sum(g['overrides']==0 for g in rows),
                overflow_games=sum(g['overflow']>0 for g in rows), overflow=total('overflow'),
                utility_per_game=total('utility6')/(6*games), advantage_per_game=total('advantage6')/(6*games),
                batched_ns_per_decision=total('batch_ns')/n)


def breakdown(rows, predictions):
    result = {'all':summarize(rows, predictions)}
    for field, values in [('track', TRACKS), ('seat', (0,1))]:
        for v in values:
            ids = [i for i,g in enumerate(rows) if g[field]==v]
            result[f'{field}_{v}'] = summarize([rows[i] for i in ids], [predictions[i] for i in ids])
    return result


def gate(rows):
    # Each map has exactly four deals x two tracks x two seats in the test panel.
    maps = sorted(set(g['level'] for g in rows))
    assert len(maps)==24 and all(sum(g['level']==m for g in rows)==16 for m in maps)
    units = np.array([[sum(g[key] for g in rows if g['level']==m)
                       for key in ('utility6','advantage6')] for m in maps], dtype=np.int64)
    idx = np.random.default_rng(e.SEED+2).integers(24, size=(20000,24))
    means = units[idx].sum(1)/(24*16*6)
    ci = np.quantile(means, [.025,.975], axis=0, method='linear').T.tolist()
    first = ci[0][0] > 0
    second = first and ci[1][0] > 0
    tracks = all(sum(g['utility6'] for g in rows if g['track']==t)>0 for t in TRACKS)
    return dict(utility_ci=ci[0], advantage_ci=ci[1], advantage_confirmatory=first,
                tracks_positive=tracks, earns_on_policy_test=second and tracks)


def fit(pin, seal):
    e.index(pin, seal)
    FIT.mkdir(mode=0o700)
    model, counts = train(panel('train', pin, seal))
    with (FIT/'student.npz').open('xb') as fd:
        np.savez(fd, **{k:v.numpy() for k,v in model.state_dict().items()})
    weights = e.digest((FIT/'student.npz').read_bytes())
    preds = predict(model, panel('cal', pin, seal))
    threshold = cutoff(torch.cat([p[1] for p in preds]), torch.cat([p[3] for p in preds]))
    rows = per_game(preds, threshold)
    report = breakdown(rows, preds)
    advance = math.isfinite(threshold)
    assert advance == (report['all']['utility_per_game'] > 0)
    e.index(pin, seal)
    assert weights == e.digest((FIT/'student.npz').read_bytes())
    token = write(FIT/'freeze.json', dict(pin=pin, seal=seal, weights=weights, counts=counts,
                  threshold=threshold if advance else None, calibration=report, games=rows))
    print('freeze:', token)
    print('eligible for score' if advance else 'stop: no positive calibration utility; test remains untouched')


def frozen(pin, seal, freeze):
    e.index(pin, seal)
    raw = (FIT/'freeze.json').read_bytes()
    assert e.digest(raw)==freeze
    meta = json.loads(raw)
    assert meta['pin']==pin and meta['seal']==seal
    if meta['threshold'] is None:
        raise RuntimeError('calibration stopped; no held-out evaluation permitted')
    assert 0 <= meta['threshold'] <= 1 and meta['calibration']['all']['utility_per_game']>0
    raw = (FIT/'student.npz').read_bytes()
    assert e.digest(raw)==meta['weights']
    model = Student(torch.zeros((1,1028)), e.THIN)
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        model.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files}, strict=True)
    assert all(torch.isfinite(x).all() for x in model.state_dict().values())
    return model.eval(), meta['threshold']


def score(pin, seal, freeze):
    model, threshold = frozen(pin, seal, freeze)
    RESULT.mkdir(mode=0o700)  # Never retry a partially opened test panel automatically.
    write(RESULT/'started.json', dict(pin=pin, seal=seal, freeze=freeze))
    preds = predict(model, panel('test', pin, seal), threshold)
    rows = per_game(preds, threshold)
    report = dict(pin=pin, seal=seal, freeze=freeze, threshold=threshold,
                  metrics=breakdown(rows,preds), gate=gate(rows), games=rows)
    frozen(pin, seal, freeze)
    token = write(RESULT/'report.json', report)
    print('report:',token)
    print(e.encoded(report['gate']).decode())


def main():
    parser = ArgumentParser()
    parser.add_argument('stage', choices=('fit','score'))
    parser.add_argument('--pin', required=True)
    parser.add_argument('--seal', required=True)
    parser.add_argument('--freeze')
    args = parser.parse_args()
    if (args.stage=='score') != (args.freeze is not None):
        parser.error('--freeze required for score only')
    resource.setrlimit(resource.RLIMIT_CPU, (900,900))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    e.guard()
    if args.stage=='fit':
        fit(args.pin, args.seal)
    else:
        score(args.pin, args.seal, args.freeze)


if __name__=='__main__':
    main()
