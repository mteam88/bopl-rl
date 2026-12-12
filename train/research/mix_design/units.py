"""Prospective matched training order. No evaluator imports or path reads."""
import random

from mix_design.design import ARMS
from response.run import require

SEEDS = (66883, 48118, 48985, 51512, 54837, 50977)
CANARY = 57135


def jobs(short=False):
    draw = random.Random('FM01:paired:units:1').sample(range(40000, 72000), 12)
    require(tuple(draw[:7]) == (*SEEDS, CANARY), 'seed draw drift')
    first = random.Random('FM01:order:1').sample(range(6), 3)
    require(first == [5,4,2], 'order drift')
    return [(a, s) for i,s in enumerate((CANARY,) if short else SEEDS)
            for a in ('MF' if i in first else 'FM')]


def checkpoint(arm, short=False):
    steps = ARMS[arm].clocks(100 if short else 10000)['game_steps']
    return f'checkpoints/policy-{steps:09d}.bin'
