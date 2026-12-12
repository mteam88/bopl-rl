"""Pre-outcome sensitivity, units pp. No runs or data read. NumPy only."""
import numpy as np


def sensitivity():
    # In 6 pairs p<=.05 with positive mean iff every difference is strictly
    # positive. Vary the SD of a *whole* paired difference including game noise.
    z = np.random.default_rng(719301).standard_normal((250_000, 6))
    mean, worst = z.mean(1), z.min(1)
    half = 2.570581835636305 * z.std(1, ddof=1) / np.sqrt(6)
    for sd in (1, 1.5, 2, 3, 4):
        # For each simulated cohort, solve the three primary inequalities for
        # the minimum true mean. Boundaries have probability zero in this model.
        threshold = np.maximum.reduce([2-sd*mean, -sd*worst, sd*(half-mean)])
        chances = [np.mean(threshold < effect) for effect in (0, 2, 3, 4, 5)]
        yield (sd, *chances, np.quantile(threshold,.8))


if __name__ == '__main__':
    print('SD_pp,null,plus2,plus3,plus4,plus5,effect80_pp')
    for values in sensitivity():
        print(','.join(f'{v:.5f}' for v in values))
