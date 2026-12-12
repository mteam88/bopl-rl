"""Read-only KX01/TX01 reconstruction. No trainer, scorer, evaluator or GPU imports."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations_with_replacement, cycle, product
import json
import math
from pathlib import Path
import random
import statistics
import struct
import sys

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))
from defense_audit import audit as d
from defense_audit.audit import ARMS, KITS, MAPS, METRICS, POOL, canonical, digest, require

GATE = 'ef5a4726a82fa437ac9ee7ca03953b1ea0b7e4b96bc8629974221374a842e8ee'
FOLDERS = {'KX01':'kit_transfer01', 'TX01':'response_transfer01'}
RIVALS = {'KX01':('70b','s2'), 'TX01':('k2','s2')}
PRIMARY = {'KX01':'random', 'TX01':'novel'}
N = 4*MAPS
GAMES = N*3*2*3*2


def key(ids):
    return tuple(sorted(ids))


def exclusion_set(training):
    # D01 gate indices 0..15; then 8 target, 8 broad per training seed.
    seen = [training.copy() for _ in KITS]
    for index in range(144):
        if index >= 16 and index % 16 >= 8:
            continue
        used = seen[index % 4]
        goal = len(used)+MAPS
        stream = random.Random(f'D01:{472000000+index*1000}')
        while len(used) < goal:
            used.add(key(stream.choices(POOL, k=3)))
    blocked = set.union(*seen)
    require(len(training)==512 and len(blocked)==6311, 'D01 exclusions')
    return blocked


def defenders(protocol, training):
    blocked = exclusion_set(training)
    for stage in ('TX01','KX01'):
        buckets = {n:[] for n in range(1,4)}
        for t in combinations_with_replacement(POOL,3):
            if t not in blocked:
                buckets[len(set(t))].append(t)
        sizes = (23,465,971) if stage=='TX01' else (23,432,508)
        require(tuple(map(len,buckets.values()))==sizes, 'defender buckets')
        rng = random.Random('TX01:defenders' if stage=='TX01' else 'KX01:defenders:order')
        counts = rng if stage=='TX01' else random.Random('KX01:defenders:counts')
        for group in buckets.values():
            rng.shuffle(group)
        draws = [rng.sample(buckets[len(set(counts.choices(POOL,k=3)))].pop(),3) for _ in range(N)]
        unique = set(map(key,draws))
        require(len(unique)==N and unique.isdisjoint(blocked), 'defender overlap')
        if stage==protocol:
            return draws
        blocked.update(unique)


def shared(kit):
    # Original loadouts each contain three different abilities.
    return max(len(set(kit).intersection(original)) for original in KITS)


def fixtures(protocol, training):
    enemies = defenders(protocol,training)
    replace = random.Random('KX01:attacks:replace')
    ids = sorted(set(POOL).difference(*KITS))
    alternatives = cycle(replace.sample(ids,29))
    attack = random.Random('KX01:attacks:random')
    for k,original in enumerate(KITS):
        base = (487000000 if protocol=='KX01' else 483000000) + 1000*k
        maps = d.permutation(base ^ 0x5A5A5A5A, MAPS)
        require(sorted(maps)==list(range(MAPS)), 'map permutation')
        if protocol=='KX01':
            changed = []
            for slot in range(3):
                for _ in range(41+(slot==k%3)):
                    changed.append(original[:slot]+[next(alternatives)]+original[slot+1:])
            replace.shuffle(changed)
            variants = {'original':[original]*MAPS, 'replace':changed,
                        'random':[attack.choices(POOL,k=3) for _ in maps]}
        else:
            variants = {f't{i}':[original[i:]+original[:i]] for i in range(3)}
        for tag,attacks in variants.items():
            kw = dict(pairs=MAPS, maps=list(range(MAPS)), seed_base=base, swap_kits=False,
                      a_kits=attacks, b_kits=enemies[k*MAPS:(k+1)*MAPS], n_slots=2*MAPS,
                      n_threads=10, max_ticks=10800, use_bf16=False, delay_a=0, delay_b=0,
                      temp_a=[1.]*3, temp_b=[1.]*3)
            rows = []
            for pair,m in enumerate(maps):
                a,b = attacks[pair%len(attacks)],kw['b_kits'][pair]
                for seat,both in enumerate((a+b,b+a)):
                    rows.append(dict(pair=pair, seed=base+pair, map=m, side=seat, kits=both, a_kit=a))
            yield k,tag,kw,rows


def draw_stats(grid, training):
    attacks,enemies = ([kit for _,tag,kw,_ in grid if tag=='random' for kit in kw[role]]
                       for role in ('a_kits','b_kits'))
    return dict(worlds=len(attacks), unique_ordered=len(set(map(tuple,attacks))),
                unique_unordered=len(set(map(key,attacks))), original_ordered=sum(a in KITS for a in attacks),
                max_shared_ids=dict(Counter(map(shared,attacks))),
                unordered_training_defender=sum(key(a) in training for a in attacks),
                defender_distinct_ids=dict(Counter(len(set(b)) for b in enemies)))


def batches(protocol,grid):
    for k,tag,kw,rows in grid:
        for rival,pilot in product(RIVALS[protocol],ARMS):
            yield f'k{k}_{tag}_{rival}_{pilot}',k,tag,rival,pilot,kw,rows


def task_bytes(row, rival):
    bits = [112,16 if rival=='k2' else 112]
    if row['side']:
        bits.reverse()
    # Native little-endian ABI: scripted bot kinds/levels, delay, action flags and pad all zero.
    return struct.pack('<III7B9xii',row['seed'],row['map'],10800,row['side'],*row['kits'],*bits)


def fingerprint(protocol, grid, paths):
    h = sha256()
    for name,_,_,rival,pilot,kw,rows in batches(protocol,grid):
        h.update(canonical([name,str(paths[pilot]),str(paths[rival]),kw,rows]))
        h.update(b''.join(task_bytes(r,rival) for r in rows))
    return h.hexdigest()


def identities(protocol, rl):
    # Bind both pilots and parent to the already independently verified D01 gate.
    gate = d.record(rl/'defense01/gate/summary.json')
    require(digest(canonical(gate))==GATE and gate['advance'] is True, 'D01 closure')
    paths,training = d.provenance(rl,gate['models'])
    spec = d.record(rl/'defense01/plan.json')['spec']
    broad = dict(zip(('70b','s2'),spec['panel']['broad'],strict=True))
    rivals = {}
    for r in RIVALS[protocol]:
        if r=='k2':
            path = rl/'benchmarks/k2-s912/policy-1333395456.bin'
            rivals[r] = json.loads((SOURCE/'horizon/frozen.json').read_bytes())['opponents']['k2']
            identity = dict(zip(('sha256','metadata_sha256'),rivals[r],strict=True))
        else:
            identity = rivals[r] = broad[r]
            path = d.ROOT/identity['path']
        meta = d.checkpoint(path, identity)
        expected = (256,0,16) if r=='k2' else (512,1,112)
        require((meta['hidden'],meta.get('aim_ar',0),meta['v4_shape']['ablate'])==expected,'rival shape')
        paths[r] = path
    return paths,training,spec['environment'],rivals,dict(pilots=gate['models'],gate_sha256=GATE)


def frozen(protocol, folder, paths, training, env, rivals, grid):
    transfer = SOURCE/'response_transfer/transfer.py'
    out = dict(protocol=protocol, upstream=d.PIN, schedule_sha256=fingerprint(protocol,grid,paths),
               environment=dict(env,BOPL_RL_LOG_DIR=str(folder/'logs')), rivals=rivals)
    if protocol=='KX01':
        kit = SOURCE/'kit_transfer'
        files = (kit/'kit_transfer.py',kit/'README.md',transfer)
        out.update(games=GAMES, audit=draw_stats(grid,training),
                   inputs={str(f.relative_to(d.ROOT)):digest(f.read_bytes()) for f in files})
    else:
        out.update(inputs={f.name:digest(f.read_bytes()) for f in (transfer,transfer.with_name('README.md'))})
    return out


def validate_batch(raw, receipt, tasks, a, b, base):
    rows = [json.loads(line,object_pairs_hook=d.unique) for line in raw.splitlines()]
    require(len(rows)==len(tasks)==2*MAPS,'incomplete batch')
    counts = Counter(r['outcome'] for r in rows)
    expected = dict(sha256=digest(raw), games=2*MAPS, pairs=MAPS, delay_a=0, delay_b=0,
                    wins=counts['a'], draws=counts['draw'], losses=counts['b'])
    require(canonical(expected)==canonical(receipt),'raw receipt mismatch')
    for i,(row,task) in enumerate(zip(rows,tasks,strict=True)):
        want = dict(task,a=a,b=b,seed_base=base)
        require(canonical(want)==canonical({k:row[k] for k in want}),f'game {i}: schedule or model drift')
        t,kind,who = row['ticks'],row['draw_kind'],row['outcome']
        require(type(t) is int and 0<t<=10800 and (kind=='timeout')==(t==10800)
                and ((who in ('a','b') and kind is None) or
                     (who=='draw' and kind in ('both-dead','neither-won','timeout'))), f'game {i}: result')
        points = {'a':2,'b':0,'draw':1}[who]
        yield task,dict(games=1,wins=int(who=='a'),losses=int(who=='b'),draws=int(who=='draw'),ticks=t,
                        score=points,late_as_draw=1 if t>=6960 else points,
                        late_rate=2*int(t>=6960),timeout_rate=2*int(t==10800))


def interval(values):
    require(len(values)==MAPS,'unit count')
    mean = math.fsum(values)/MAPS
    sd = statistics.stdev(values)
    radius = 1.6573363970486297*sd/math.sqrt(MAPS)
    return dict(delta=mean,sd=sd,lower95=mean-radius,upper95=mean+radius,paired_deltas=values)


def lift(group, metric='score'):
    a,b,base = (group[p] for p in ARMS)
    n = base['games']
    require(a['games']==b['games']==n>0,'pilot imbalance')
    return (a[metric]+b[metric]-2*base[metric])/(4*n)


def summarize(protocol, grid, paths, records, load):
    # A half-point is one integer. Average two responses but subtract the base only once.
    groups = defaultdict(lambda: defaultdict(Counter))
    subsets = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    by_map = defaultdict(lambda: defaultdict(Counter))
    names = set()
    for name,k,tag,rival,pilot,kw,rows in batches(protocol,grid):
        require(name not in names,'duplicate block')
        names.add(name)
        track = {'t0':'original','t1':'novel','t2':'novel'}.get(tag,tag)
        games = validate_batch(load(name),records[name],rows,str(paths[pilot].resolve()),
                               str(paths[rival].resolve()),kw['seed_base'])
        for row,counts in games:
            groups[track][pilot].update(counts)
            by_map[track,row['map']][pilot].update(counts)
            labels = [rival, f'seat_{row["side"]}']
            if protocol=='TX01':
                labels += [f'kit_{k}', f'rotation_{tag[1]}']
            else:
                labels.append(f'block_{k}')
                if track=='random':
                    labels.append(f'shared_{shared(row["a_kit"])}')
                if track=='replace':
                    slot, = (j for j in range(3) if row['a_kit'][j]!=KITS[k][j])
                    labels.append(f'slot_{slot}')
            for label in labels:
                subsets[track][label][pilot].update(counts)
    require(len(names)==72 and names==set(records),'block inventory')
    games = sum(c['games'] for g in groups.values() for c in g.values())
    require(games==GAMES==17856,'total games')
    panels,diagnostics = {},{}
    for track,group in groups.items():
        n = 32 if track=='novel' else 16
        maps = [by_map[track,m] for m in range(MAPS)]
        require(all(g[p]['games']==n for g in maps for p in ARMS),'wrong games/map')
        require(all(group[p]['games']==n*MAPS for p in ARMS),'pilot denominator')
        pooled = {metric:interval([lift(g,metric) for g in maps]) for metric in METRICS}
        splits = {label:{p:d.rates(g[p]) for p in ARMS} for label,g in subsets[track].items()
                  if not label.startswith('seat_')}
        panels[track] = dict(pilots={p:d.rates(group[p]) for p in ARMS},pooled=pooled,splits=splits)
        diagnostics[track] = dict(games_per_pilot=n*MAPS, games_per_map_per_pilot=n,
            responders={p:(group[p]['score']-group['base']['score'])/(2*n*MAPS) for p in ARMS[:2]},
            splits={label:dict(games_per_pilot=g['base']['games'],lift=lift(g)) for label,g in subsets[track].items()},
            effects={metric:{k:v for k,v in x.items() if k!='paired_deltas'} for metric,x in pooled.items()})
    track = PRIMARY[protocol]
    c = panels[track]['pooled']
    pp = 2 if protocol=='KX01' else 3
    checks = {f'lift_{pp}pp':c['score']['delta']>=pp/100, 'lower_positive':c['score']['lower95']>0,
              'late_as_draw_positive':c['late_as_draw']['delta']>0, 'late_guard':c['late_rate']['upper95']<.05,
              'timeout_guard':c['timeout_rate']['upper95']<.01}
    checks.update({p:x>0 for p,x in diagnostics[track]['responders'].items()})
    checks.update({k:v['lift']>0 for k,v in diagnostics[track]['splits'].items()
                   if k in RIVALS[protocol] or k.startswith('rotation_')})
    # Never subtract marginal bounds: pair by map BEFORE computing the standard deviation.
    interaction = interval([lift(by_map[track,m])-lift(by_map['original',m]) for m in range(MAPS)])
    result = dict(games=games,unit='map',unit_order=list(range(MAPS)),panels=panels,
                  checks=checks,transfer=all(checks.values()))
    if protocol=='KX01':
        g = subsets['random']['shared_0']
        require(g['base']['games']==268*4,'disjoint world denominator')
        result['descriptive'] = dict(random_minus_original_score_lift=interaction,
            disjoint_random=dict(worlds=268,games_per_pilot=1072,score_lift=lift(g)))
    return result,diagnostics,interaction


def audit(protocol,pin,rl=d.RL):
    folder = rl/FOLDERS[protocol]
    summary = d.record(folder/'summary.json')  # No other artifact reads before this close check.
    tracks = {'original','replace','random'} if protocol=='KX01' else {'original','novel'}
    require(summary['protocol']==protocol and summary['pin']==pin and summary['games']==GAMES
            and len(pin)==64 and type(summary['transfer']) is bool and summary['unit']=='map'
            and summary['unit_order']==list(range(MAPS)) and set(summary['panels'])==tracks
            and len(summary['receipt_sha256'])==64 and summary['checks']
            and summary['upstream']['gate_sha256']==GATE, 'not closed')
    paths,training,env,rivals,upstream = identities(protocol,rl)
    grid = list(fixtures(protocol,training))
    spec = frozen(protocol,folder,paths,training,env,rivals,grid)
    require(digest(canonical(spec))==pin, 'scheduler, environment, source or rival identity drift')
    receipt = d.record(folder/'receipt.json')
    require(set(receipt)=={'pin','upstream','blocks'} and receipt['pin']==pin
            and canonical(receipt['upstream'])==canonical(upstream)
            and summary['receipt_sha256']==digest(canonical(receipt)), 'receipt provenance')
    names = {b[0] for b in batches(protocol,grid)}
    require(set(receipt['blocks'])==names=={f.stem for f in folder.glob('*.jsonl')},'raw inventory')
    report,details,interaction = summarize(protocol,grid,paths,receipt['blocks'],
                                         lambda name:(folder/f'{name}.jsonl').read_bytes())
    report.update(protocol=protocol,pin=pin,upstream=upstream,receipt_sha256=digest(canonical(receipt)))
    if protocol=='KX01':
        report['audit'] = json.loads(canonical(spec['audit']))  # JSON histogram keys are strings.
    d.compare(report,summary)
    require((folder/'summary.json').read_bytes()==canonical(summary),'closure changed')
    return dict(protocol=protocol, pin=pin, summary_sha256=digest(canonical(summary)),
                receipt_sha256=report['receipt_sha256'], schedule_sha256=spec['schedule_sha256'],
                games=GAMES, worlds=N, maps=MAPS, checks=report['checks'], transfer=report['transfer'],
                diagnostics=details, **{PRIMARY[protocol]+'_minus_original_score_lift':interaction})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('protocol',choices=FOLDERS)
    parser.add_argument('--closed',required=True,metavar='FROZEN_PIN')
    args = parser.parse_args()
    print(json.dumps(audit(args.protocol,args.closed),sort_keys=True,indent=2,allow_nan=False))
