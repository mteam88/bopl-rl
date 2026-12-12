"""Design arithmetic only; no behavioral or outcome files."""
import json
import math
from pathlib import Path
from statistics import NormalDist

panels = json.loads(Path(__file__).with_name('timing.json').read_text())['panels'].values()
source = max(p['source_s']/p['roots'] for p in panels)
restart = max(p['reset_s']/p['restarts'] for p in panels)
advance = max(p['suffix_s']/p['suffix_steps'] for p in panels)

def cost(horizon, branches=10):
    return source + branches*(restart + horizon*advance)

alpha, effect = .025, .005
z = NormalDist().inv_cdf
print(f'{source=:.6f} s/fixture {restart=:.6f} s/reset+prefix {advance=:.7f} s/joint decision')
for horizon, branches in ((64,8), (64,10), (2700,10)):
    c = cost(horizon, branches)
    print(f'{horizon=} {branches=}: {c:.4f} CPU s/root; {1600*c/60:.2f} CPU min/1600')
print('Normal-approx planning only, no observed variance; target zero-null at +0.5pp')
for sd in (.05, .1, .2, 1.):
    k = (z(1-alpha)+z(.8))*sd
    n = math.ceil((k/effect)**2)
    print(f'{sd=}: 800-root MDE={100*k/math.sqrt(800):.3f} pp; {n} roots/policy, {2*cost(64)*n/3600:.2f} CPU h for both')

def cdf(n, p, k):
    return sum(math.comb(n,x)*p**x*(1-p)**(n-x) for x in range(k+1))

print('Support-only refutation of 0.5pp persistent sign gain, 97.5% per policy')
for n in (400, 1200):
    k = 0
    while cdf(n, 2*effect, k+1) <= alpha:
        k += 1
    assert cdf(n, 2*effect, k) <= alpha
    print(f'{n=} per policy {k=} max support count; zero-count upper gain={50*(1-alpha**(1/n)):.4f}pp')
    print(f'{2*n*cost(64,2)/60:.2f} to {2*n*cost(64,4)/60:.2f} projected CPU min both')
    for q in (.0001, .001, .002, .005, .01):
        print(f'{q=}: Pr(count <= k) per policy = {cdf(n,q,k):.6f}')
