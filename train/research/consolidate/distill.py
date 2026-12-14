"""Recurrent imitation on the student's own histories. No teacher in the deployed path."""
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'eval'))
import policy_v4 as v4


def joint(t, s, mask, basis):
    """Per-row forward KL for buttons, duration, and aim conditioned on buttons."""
    def categorical(a, b, allowed):
        x, y = (z.masked_fill(~allowed, -1e30).log_softmax(-1) for z in (a, b))
        return (x.exp() * (x - y)).sum(-1), x.exp()

    buttons, p = categorical(t[:,144:160], s[:,144:160], mask[:,256:272])
    duration, _ = categorical(t[:,160:165], s[:,160:165], mask[:,272:])
    aim, _ = categorical(*(z[:,:144].reshape(-1,16,9) @ basis.T for z in (t,s)),
                         mask[:,None,:256])
    return torch.stack([buttons, duration, (p*aim).sum(-1)], -1)


def segment(policy, obs, carry):
    """Batch the feedforward paths, preserving MinGRU order and gradients within a chunk."""
    steps, slots, _ = obs.shape
    x = policy.encode_obs(obs.flatten(0,1)).reshape(steps, slots, -1)
    outputs = []
    for row in x.unbind():
        y, carry = v4.mingru_step(row, carry, policy.w['mingru0'])
        outputs.append(y)
    y = torch.cat(outputs)
    if policy.shape['ffn_dim']:
        y = y + torch.relu(v4.layer_norm(y) @ policy.w['ffn_in'].T) @ policy.w['ffn_out'].T
    return (y @ policy.w['actor'].T).reshape(steps, slots, -1), carry


@torch.no_grad()
def labels(policy, obs):
    carry = policy.initial(obs.size(1))[0]
    out = []
    for chunk in obs.split(16):
        raw, carry = segment(policy, chunk, carry)
        out.append(raw)
    return torch.cat(out)


def pass_once(policy, optimizer, data, targets, order):
    obs, mask, active = data
    basis = v4.fourier_aim_matrix(4).to(obs.device)
    for cols in order.split(31):
        # Every minibatch contains whole episodes starting at zero. The weights
        # stay fixed through the history, with truncated gradients every 16 steps.
        optimizer.zero_grad(set_to_none=True)
        carry = policy.initial(len(cols))[0]
        count = active[:,cols].sum().clamp_min(1)
        for start in range(0, len(obs), 16):
            sl = slice(start, start+16)
            raw, carry = segment(policy, obs[sl,cols], carry.detach())
            costs = joint(targets[sl,cols].flatten(0,1), raw.flatten(0,1),
                          mask[sl,cols].flatten(0,1), basis)
            (costs.sum(-1).dot(active[sl,cols].flatten().float()) / count).backward()
        torch.nn.utils.clip_grad_norm_([policy.flat], 1., error_if_nonfinite=True)
        optimizer.step()
