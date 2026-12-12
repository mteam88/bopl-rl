"""One row, no search. Counterfactual outcomes enter targets, never the scorer."""
import numpy as np
import torch
from torch import nn
import features

SEEDS = (81675001, 81675002, 81675003)
ARMS = ('Y', 'State', 'Effects')


def inputs(obs, lag, menu, logp, y):
    x = features.pack(obs, lag, menu, logp)
    assert y.shape == (len(obs), 512) and np.isfinite(y).all()
    aim, b, h = menu.transpose(2, 0, 1)
    x['y'] = y
    x['tuple'] = np.concatenate((features.AIM[aim], (aim == 0)[..., None], features.BUTTONS[b],
                                 features.HOLD[h], -np.log1p(np.maximum(-logp, 0))), -1)
    return {k: torch.from_numpy(np.ascontiguousarray(v, dtype='f')) for k, v in x.items()}


def targets(a):
    assert a.shape == (len(a), 2, 3, 4, 24) and np.isfinite(a).all()
    avg = a.mean(1)
    aux = avg[..., [8, 9, 12, 13, 14, 15, 16, 17, 20, 21, 22, 23]]
    z = np.concatenate([avg[:, 2, :, :1], aux.transpose(0, 2, 1, 3).reshape(len(a), 4, 36)], -1)
    return torch.tensor(z - z.mean(1, keepdims=True), dtype=torch.float32)


def projection(n, width):
    return nn.Sequential(nn.Linear(n, width), nn.LayerNorm(width), nn.SiLU())


class Scorer(nn.Module):
    def __init__(self, x, structured):
        super().__init__()
        self.tokens = nn.ModuleDict()
        self.action_key = 'action' if structured else 'tuple'
        n = 512
        if structured:
            for name in ('slimes', 'entities'):
                self.tokens[name] = projection(x[name].shape[-1], 16)
            n += x['context'].shape[-1] + 32
        self.context = projection(n, 64)
        self.action = projection(x[self.action_key].shape[-1], 64)
        self.score = nn.Sequential(projection(192, 64), nn.Linear(64, 37))

    def forward(self, x):
        parts = [nn.functional.layer_norm(x['y'], (512,))]
        if self.tokens:
            parts.append(x['context'])
        for name, embed in self.tokens.items():
            m = x[name + '_mask'].unsqueeze(-1)
            parts.append((embed(x[name])*m).sum(1) / m.sum(1).clamp_min(1))
        ctx = self.context(torch.cat(parts, -1))[:, None].expand(-1, 4, -1)
        act = self.action(x[self.action_key])
        out = self.score(torch.cat((ctx, act, ctx*act), -1))
        return out - out.mean(1, keepdim=True)


def fit(x, labels, ntrain, arm, seed):
    assert arm in ARMS and 0 < ntrain < len(x['y']) and len(labels) == ntrain
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    net = Scorer(x, arm != 'Y')
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
    y = labels / labels.square().mean((0, 1)).sqrt().clamp_min(.01)
    def batch(ix):
        return {k: t[ix] for k,t in x.items() if arm != 'Y' or k in ('tuple', 'y')}
    for _ in range(10):
        for ix in torch.randperm(ntrain, generator=rng).split(128):
            error = (net(batch(ix)) - y[ix]).square()
            loss = error[..., 0].mean()
            if arm == 'Effects':
                loss = loss + error[..., 1:].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
    with torch.no_grad():
        net.eval()
        predictions = []
        for ix in torch.arange(ntrain, len(x['y'])).split(128):
            b = batch(ix)
            out = net(b)
            for k in ('action', 'tuple'):
                if k in b:
                    b[k] = b[k].flip(1)
            torch.testing.assert_close(net(b), out.flip(1), rtol=1e-5, atol=1e-6)
            predictions.append(out[..., 0])
        q = torch.cat(predictions).numpy().astype(float)
        assert np.isfinite(q).all()
    return net, q
