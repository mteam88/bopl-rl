"""Equalize each film family's contribution to each recurrent distillation update."""
import torch

SIZES = (64,64,120)
GROUPS = ('roll','bow','rehearsal')
BATCHES = 8


def layout():
    cursor = 0
    for name,width in zip(GROUPS,SIZES,strict=True):
        yield name,slice(cursor,cursor+width)
        cursor += width


def counts(lengths):
    """Effective decisions, including those that start at tick 2220 or later."""
    assert len(lengths)==248 and min(lengths)>0
    return {name:dict(decisions=sum(lengths[sl]),from_2220=sum(max(n-555,0) for n in lengths[sl]))
            for name,sl in layout()}


def balanced(active,rng):
    """Return weights and column order accepted by consolidate.distill.pass_once.

    Every 31-column update has mass 1:1:2. The optimizer divides by the total
    mass (four), so its minimum denominator of one never alters that ratio.
    """
    if active.ndim!=2 or active.shape[1]!=248 or active.dtype!=torch.bool:
        raise ValueError('active matrix')
    if not active[0].all() or (active[1:] & ~active[:-1]).any():
        raise ValueError('not contiguous games')
    weights = torch.zeros_like(active,dtype=torch.float32)
    order = []
    for (_,sl),size,mass in zip(layout(),SIZES,(1.,1.,2.),strict=True):
        cols = (torch.randperm(size,generator=rng)+sl.start).reshape(BATCHES,-1).to(active.device)
        valid = active[:,cols]
        weights[:,cols] = valid.float()*(mass/valid.sum((0,2)).float())[None,:,None]
        order.append(cols)
    return weights,torch.cat(order,dim=1).flatten()
