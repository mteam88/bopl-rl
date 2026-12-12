"""RP01 loss and decision prototype. No simulator, forecast or policy imports."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def packet(action):
    # Aim index is circular. Buttons are simultaneous bits; hold is categorical.
    aim, buttons, hold = action.long().unbind(-1)
    theta = aim.float().unsqueeze(-1) * (math.tau / 256)
    bits = (buttons.unsqueeze(-1) >> torch.arange(4)) & 1
    return torch.cat((theta.sin(), theta.cos(), bits.float(), F.one_hot(hold, 5).float()), -1)


class Student(nn.Module):
    def __init__(self, train_context, thin):
        super().__init__()
        self.register_buffer('mean', train_context.mean(0))
        self.register_buffer('scale', train_context.std(0, unbiased=False).clamp_min(1e-4))
        self.register_buffer('correction', torch.tensor([math.log(thin), 0., 0.]))
        self.trunk = nn.Sequential(nn.Linear(1028+11, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU())
        self.trigger = nn.Linear(32, 3)
        self.rank = nn.Sequential(nn.Linear(32+11, 32), nn.SiLU(), nn.Linear(32, 1))

    def gate(self, context, raw):
        norm = ((context-self.mean)/self.scale).clamp(-8, 8)
        z = self.trunk(torch.cat((norm, packet(raw)), -1))
        return self.trigger(z), z

    def risk(self, logits):
        # Fit CE to thinned sampling distribution; correct at prediction ONLY.
        return (logits + self.correction).softmax(-1)[:, 2]

    def preference(self, z, alternatives):
        shared = z.unsqueeze(1).expand(-1, alternatives.shape[1], -1)
        return self.rank(torch.cat((shared, packet(alternatives)), -1)).squeeze(-1)

    def loss(self, context, menu, kind, scores):
        logits, z = self.gate(context, menu[:, 0])
        loss = F.cross_entropy(logits, kind.long())
        valid = kind == 2
        if not valid.any():
            return loss
        pred = self.preference(z[valid], menu[valid, 1:])
        known = scores[valid, 1:]
        if not torch.all((known >= -1) & (known <= 1)) or (known.amax(1) < 0).any():
            raise ValueError('incomplete actionable forecast')
        best = (known == known.amax(1, keepdim=True)).float()
        return loss + F.cross_entropy(pred, best / best.sum(1, keepdim=True))


@torch.no_grad()
def credits(kind, scores, rank):
    """Expected best-action hits, integrating out random tie breaks. Not match points."""
    valid = kind == 2
    best = (scores[:, 1:] == scores[:, 1:].amax(1, keepdim=True)) & valid[:, None]
    top = rank == rank.amax(1, keepdim=True)
    return (top & best).sum(1) / top.sum(1), best.float().mean(1)


@torch.no_grad()
def cutoff(cal_risk, cal_hits):
    """Max expected correct interventions minus all other interventions; stricter on ties."""
    if not torch.isfinite(cal_risk).all() or not torch.isfinite(cal_hits).all():
        raise ValueError('nonfinite calibration values')
    risk, order = cal_risk.sort(descending=True)
    end = torch.unique_consecutive(risk, return_counts=True)[1].cumsum(0)-1
    # Every tie probability is an integer number of sixths. Compare in exact units.
    units = (cal_hits[order] * 6).round().long()
    net = (2 * units - 6).cumsum(0)[end]
    if not len(net) or net.max() <= 0:
        return math.inf
    return risk[end[net.argmax()]].item()
