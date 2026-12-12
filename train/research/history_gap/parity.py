"""Same-state FP32 preflight on archived inputs. No scheduling, simulator or scoring here."""
from copy import copy
from unittest.mock import patch

import torch


def transposed(actor):
    # FastV4Actor materializes contiguous transposes; reference multiplies by strided
    # views of contiguous weights. Isolate this difference WITHOUT changing values.
    out = copy(actor)
    view = lambda w: w.t().contiguous().t() if w is not None else None
    for k, v in vars(actor).items():
        if k.endswith('_t'):
            setattr(out, k, list(map(view, v)) if isinstance(v, list) else view(v))
    out.sets = [(*spec, view(w1), view(w2), emb) for *spec, w1, w2, emb in actor.sets]
    return out


def tally(stats, name, got, want):
    assert got.shape == want.shape and torch.isfinite(got).all() and torch.isfinite(want).all()
    diff = (got - want).abs()
    fail = ~torch.isclose(got, want, atol=2e-4, rtol=2e-5)
    s = stats.setdefault(name, dict(elements=0, above_tolerance=0, rows_above=0, max_abs=0.))
    s['elements'] += got.numel()
    s['above_tolerance'] += int(fail.sum())
    s['rows_above'] += int(fail.flatten(1).any(1).sum())
    s['max_abs'] = max(s['max_abs'], float(diff.max()))


@torch.inference_mode()
def preflight(gpu, actor, snapshots, capture, batch=248):
    reference = actor.policy
    same_layout = transposed(actor)
    head_only = copy(actor)
    head_only.w_actor_t = same_layout.w_actor_t
    stats = {}
    # Same generator position for all variants; compare logits for *the same* combo.
    gen = torch.Generator().manual_seed(20261212)
    sample = gpu._sample_categorical
    for start in range(0, len(snapshots), batch):
        part = snapshots[start:start+batch]
        n = len(part)
        obs, mask, state = (torch.stack(values) for values in zip(*(part + [part[-1]]*(batch-n))))
        state = state.transpose(0, 1).contiguous()
        raw, hidden = reference.step_raw(obs, state)
        for tag, variant in [('fast', actor), ('head_view', head_only), ('all_views', same_layout)]:
            tap = capture(variant.w_actor_t)
            calls = []

            def trace(logits, allowed, temp, gen):
                calls.append((logits, allowed))
                if tag == 'fast':
                    return sample(logits, allowed, temp, gen)
                return actions[:, (1, 2, 0)[len(calls)-1]].long()

            with patch.object(gpu, '_sample_categorical', trace), patch.object(variant, 'w_actor_t', tap):
                taken, updated = variant.act(obs, mask, state, gen=gen)
            if tag == 'fast':
                actions = taken
                expected, _ = reference.game_logits(raw, buttons=actions[:, 1])
            buttons, hold, aim = calls
            actual, allowed = [torch.cat(tensors, dim=1) for tensors in zip(aim, buttons, hold)]
            assert torch.equal(allowed, mask != 0) and torch.equal(actions, taken)
            tally(stats, tag+'_decoded', actual[:n], expected[:n])
            tally(stats, tag+'_state', updated.transpose(0,1)[:n], hidden.transpose(0,1)[:n])
            tally(stats, tag+'_raw', tap.row[:n], raw[:n,:-1])
            if tag == 'fast':
                # Compare both decoders given bit-identical raw rows and buttons.
                decoded, _ = reference.game_logits(torch.cat((tap.row, raw[:, -1:]), 1), actions[:, 1])
                tally(stats, 'decoder_only', actual[:n], decoded[:n])
                for key, sl in [('aim', slice(256)), ('button_hold', slice(256,277))]:
                    tally(stats, key, actual[:n,sl], expected[:n,sl])
                for key, sl in [('aim', slice(256)), ('button', slice(256,272)), ('hold', slice(272,277))]:
                    p, q = [torch.softmax(r[:n,sl].double().masked_fill(~allowed[:n,sl], -torch.inf), 1)
                            for r in (actual, expected)]
                    tv = (p-q).abs().sum(1)/2
                    rec = stats.setdefault(key+'_tv', dict(mean=0., max=0., flips=0))
                    rec['mean'] += float(tv.sum())/len(snapshots)
                    rec['max'] = max(rec['max'], float(tv.max()))
                    rec['flips'] += int((p.argmax(1) != q.argmax(1)).sum())
    return dict(rows=len(snapshots), batch=batch, seed=20261212, metrics=stats)
