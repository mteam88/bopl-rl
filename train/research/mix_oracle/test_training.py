"""Synthetic only. Scalar trace producer; never import the trainer or its verifier."""
import collections
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import training as t

SEED = 57135
MAPS = [m for m in range(124) if m % 10]
ABILITIES = [i for i in range(2,39) if i not in (12,15)]
N = 3775744
ZERO = hashlib.sha256(bytes(4*N)).hexdigest()
PARENT = dict(sha256=ZERO, metadata_sha256='9'*64)


def enc(x):
    return (json.dumps(x, separators=(',',':'), sort_keys=True)+'\n').encode()


def hashof(data):
    return hashlib.sha256(data if isinstance(data, bytes) else enc(data)).hexdigest()


def write(path, obj):
    path.write_bytes(enc(obj))
    return hashof(obj)


def xs(x):
    x ^= (x << 13) & 0xffffffff
    x ^= x >> 17
    return x ^ ((x << 5) & 0xffffffff)


def games(i, bank):
    x = ((SEED ^ i)*747796405+2891336453) & 0xffffffff
    s = (2654435761*i & 0xffffffff) ^ 0x9e3779b9 ^ SEED
    while True:
        x = xs(xs(x))
        arena = MAPS[x % 111]
        kit = []
        for _ in range(6):
            x = xs(x)
            kit.append(ABILITIES[x%35])
        if bank >= 0:
            s = xs(s)
        yield arena, s & 1 if bank >= 0 else 0, kit


def slots(arm, i):
    if arm == 'F':
        b, j = divmod(i, 48)
        base = b*144
        bank = i%2
        live, idle = base+48+24*bank+j//2, base+96+j
        return bank, [base+j, *([idle, live] if bank else [live, idle])]
    b,j = divmod(i, 32)
    base = b*80
    learner = base+3*(j//2)
    if i%2 == 0:
        return -1, [learner,learner+1]
    bank = (i//2)%2
    live, idle = base+48+8*bank+j//4, base+64+j//2
    return bank, [learner+2, *([idle, live] if bank else [live, idle])]


def clocks(arm,u):
    return dict(zip(('learner_steps','game_steps','opponent_game_decisions','padded','self_play_learner'),
                    [u*k for k in ((24576,49152,24576,73728,0) if arm=='F' else (24576,32768,8192,40960,16384))]))


def trace(root, arm, n=100):
    workers = 192 if arm == 'F' else 128
    gens = [games(i, slots(arm,i)[0]) for i in range(workers)]
    for gen in gens:
        next(gen)
    active = [next(gen) for gen in gens]
    ordinal = [2]*workers
    roles = {k:collections.Counter() for k in ('self','historical_learner','frozen')}
    groups = {k:collections.Counter() for k in ('self','bank0','bank1')}
    arena_counts = collections.Counter()
    lines, banks = [], []
    with (root/'deals.bin').open('wb') as f:
        for u in range(n+1):
            for i in range(workers):
                b, rows = slots(arm,i)
                if u and (i+u)%5 == 0:
                    for j in range(1+int((i+u)%15 == 0)):
                        arena, seat, kit = active[i]
                        g = groups['self' if b<0 else f'bank{b}']
                        g['games'] += 1
                        g['reconstruction_only' if j else 'boundary_witnessed'] += 1
                        arena_counts[str(arena)] += 1
                        for slot, ability in enumerate(kit):
                            role = 'self' if b<0 else ('historical_learner' if slot//3 == seat else 'frozen')
                            roles[role][str(ability)] += 1
                        if b >= 0:
                            g[f'learner_seat_{seat}'] += 1
                        active[i] = next(gens[i])
                        ordinal[i] += 1
                arena, seat, kit = active[i]
                f.write(struct.pack('<32i', len(rows),2,2 if b>=0 else 0,b+1,seat,b,ordinal[i],u*128,
                                    *rows,*([-1]*(14-len(rows))),*kit,arena,0,0,0))
            counters = clocks(arm,u)
            del counters['padded'], counters['self_play_learner']
            lines.append(dict(counters, matches=arena_counts.total(), map_matches=dict(arena_counts),
                              learner_terminals=arena_counts.total()+groups['self']['games'],
                              delays=[1,1], flags=[1,1], writers=[0,0]))
            banks.append([groups[k]['games'] for k in ('bank0','bank1')])
    (root/'counts.jsonl').write_bytes(b''.join(map(enc,lines)))
    exposure = dict(matches=arena_counts.total(), clocks=clocks(arm,n), maps_seen=len(arena_counts),
                    by_route=groups, slots_by_ability={k:{str(a):v[str(a)] for a in ABILITIES} for k,v in roles.items()})
    return exposure, lines, banks


def rates(g):
    w, d = g//3, g//5
    return dict(games=g, draws=d, winrate=w/g if g else None, score=(w+.5*d)/g if g else None)


def pool(pair):
    bs = [dict(rates(g), opponent='self@0', group='all', pending=None, score_at_swap=0.0, epochs_to_align=0)
          for g in pair]
    g,w,d = sum(pair), sum(k//3 for k in pair), sum(k//5 for k in pair)
    item = dict(name='self@0',step=0,learner_steps=0,games=g,winrate=w/g if g else None,
                score=(w+.5*d)/g if g else None)
    return dict(schema=2,size=1,entries=[item],banks=bs,winrate=item['winrate'],
                pfsp=dict(games=g,candidates=1,draws=0,serving=1))


def metrics(arm, lines, banks):
    rows = []
    for u in (1,100):
        c = clocks(arm,u)
        row = dict(update=u, step=c['game_steps'], native_agent_steps=c['padded'], learner_steps=c['learner_steps'],
                   opponent_game_decisions=c['opponent_game_decisions'], learner_fraction=.5 if arm=='F' else .75,
                   matches=lines[u]['matches'], map_matches=lines[u]['map_matches'], overlap=True,
                   pool_opponents=['self@0']*2, script_assignments={}, pool=pool(banks[min(u+1,100)]),
                   behavior=dict(totals=dict(episodes=lines[u]['learner_terminals']-lines[u-1]['learner_terminals'])),
                   entropy_coefficient=.0005*2**(-(u-1)*24576/30000000),prio_beta=.2+.8*(u-1)/10000,
                   learning_rate=2e-5, env=dict(hold_1=4,latched_decisions=12),free_fraction=.25,
                   style=dict(terms=dict(early_kill=dict(pay_per_decision=.01)),scale=1,paid_per_decision=.01),
                   style_paid=.01,style_scale=1,elapsed=u,wall_seconds=1,learner_sps=24576,
                   set_overflow=[0]*4,set_rows=[1.,3.,18.,1.],set_overflow_updates=0 if u==1 else 2,
                   set_overflow_total=[0,0,0 if u==1 else 96,0])
        row['style/early_kill'] = .01
        row.update(dict.fromkeys('policy_loss value_loss kl entropy gradient_norm clip_fraction mean_reward'.split(), .02))
        rows.append(row)
    return rows


def pack(path, bursts=(48,48)):
    used = [12288,36864,221184,12288]
    blob = b''.join(struct.pack('<13i',0,0,e,0,*used,12288,0,0,0,0) for e in [0,*bursts,*([0]*97)])
    path.write_bytes(blob)
    return dict(trace_sha256=hashof(blob), observed_minibatches=100, unseen_minibatches=100,
                sampled_slots_observed=1228800, overflow_updates=2, by_set_updates=[0,0,2,0],
                retained=[k*100 for k in used], dropped=[0,0,96,0], peak_dropped=[0,0,48,0],
                demand=[1228800,3686400,22118496,1228800], observed_entity_affected_slots_bounds=[2,96])


def change(path, index, value):
    with path.open('r+b') as f:
        f.seek(4*index)
        f.write(struct.pack('<i',value))


class Scratch(unittest.TestCase):
    def setUp(self):
        t.guard()
        d = tempfile.TemporaryDirectory(dir='/tmp')
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)


class Boundaries(Scratch):
    def test_role_ledger(self):
        for arm in 'FM':
            expected, data, banks = trace(self.root,arm)
            exposure, _, totals, terms = t.replay(self.root,arm,SEED,MAPS[::-1],100)
            self.assertEqual(enc(exposure),enc(expected))
            self.assertEqual(totals[:,1:].tolist(), banks)
            self.assertEqual(terms.tolist(), [d['learner_terminals'] for d in data])
            self.assertEqual(int(totals[-1,0]), data[-1]['learner_terminals']-data[-1]['matches'])
            self.assertEqual(bool(totals[-1,0]),arm=='M')

    def test_trace_faults(self):
        path = self.root/'deals.bin'
        trace(self.root,'M',25)
        raw = path.read_bytes()
        for k,v,reason in [(0,3,'routing'),(4,1,'seat'),(5,0,'routing'),(6,3,'ordinal'),(7,1,'clock'),
                           (8,9,'routing'),(32+9,11,'routing'),(22,1,'kit'),(28,200,'map'),(29,1,'pins'),
                           (128*32+6,131,'ordinal')]:
            with self.subTest(k=k):
                change(path,k,v)
                with self.assertRaisesRegex(ValueError,reason):
                    t.replay(self.root,'M',SEED,MAPS,25)
                path.write_bytes(raw)
        for j in range(1,26):
            change(path,j*128*32+6,2)
        with self.assertRaisesRegex(ValueError,'reset gap'):
            t.replay(self.root,'M',SEED,MAPS,25)
        path.write_bytes(raw[:-1])
        with self.assertRaisesRegex(ValueError,'length'):
            t.replay(self.root,'M',SEED,MAPS,25)

    def test_counters(self):
        _, lines, _ = trace(self.root,'M',6)
        path = self.root/'counts.jsonl'
        for k in lines[-1]:
            raw = dict(lines[-1])
            if k=='map_matches':
                raw[k] = {}
            elif k=='learner_terminals':
                raw[k] = raw['matches']
            elif type(raw[k]) is list:
                raw[k] = [1-raw[k][0],raw[k][1]]
            else:
                raw[k] += 1
            path.write_bytes(b''.join(map(enc,lines[:-1]+[raw])))
            with self.subTest(k=k), self.assertRaisesRegex(ValueError,'counters 6'):
                t.replay(self.root,'M',SEED,MAPS,6)
        path.write_bytes(b''.join(map(enc,lines)) + b'\n')
        with self.assertRaisesRegex(ValueError,'extra counters'):
            t.replay(self.root,'M',SEED,MAPS,6)

    def test_clocks(self):
        _,lines,banks = trace(self.root,'M')
        args = t.replay(self.root,'M',SEED,MAPS,100)[1:]
        p = self.root/'metrics.jsonl'
        for k,v in [('pool',pool(banks[1])),('pool',pool([banks[2][0]+1,banks[2][1]])),
                    ('behavior',dict(totals=dict(episodes=lines[1]['matches']))),('step',24576),
                    ('native_agent_steps',32768),('prio_beta',.199),('overlap',False),('learner_fraction',.5)]:
            rows = metrics('M',lines,banks)
            rows[0][k] = v
            p.write_bytes(b''.join(map(enc,rows)))
            with self.subTest(k=k), self.assertRaises(ValueError):
                t.metrics(p,'M',100,*args)

    def test_credit(self):
        start = [(0,0,0)]*2
        self.assertEqual(t.credits(pool([0,0]),[0,0],start),start)
        for field,value in [('score',.99),('winrate',.49),('draws',False),('pending','self@1')]:
            sample = pool([10,10])
            sample['banks'][1][field] = value
            with self.assertRaises(ValueError):
                t.credits(sample,[10,10],start)
        with self.assertRaises(ValueError):
            t.credits(pool([10,10]),[10,10],[(4,1,1),start[1]])

    def test_packing(self):
        _,lines,banks = trace(self.root,'F',100)
        rows = metrics('F',lines,banks)
        p = self.root/'packing.bin'
        self.assertEqual(pack(p),t.packing(p,100,rows))
        pack(p,(95,1))  # identical sparse metrics and cumulative losses; different peak and affected bounds
        result = t.packing(p,100,rows)
        self.assertEqual(result['observed_entity_affected_slots_bounds'],[3,96])
        self.assertEqual(result['peak_dropped'][2],95)
        for k,v in [(8,12287),(10,1),(6,221183),(2,-1),(2,400000),(0,1),(7,98305)]:
            pack(p)
            change(p,13+k,v)
            with self.subTest(k=k), self.assertRaises(ValueError):
                t.packing(p,100,rows)
        pack(p)
        rows[-1]['set_overflow_total'][2] += 1
        with self.assertRaises(ValueError):
            t.packing(p,100,rows)


def config(arm):
    f = arm == 'F'
    c = clocks(arm,100)
    workers, every, padded, ratio = (192,1,576,0.3333333730697632) if f else (128,2,320,0.6000000834465027)
    poolmask = sum(2**a for a in ABILITIES)
    env = dict(seed=SEED, players=2, banks=2, action_repeat=4, observation_delay=9, learner_delay=0,
               historical_every=every, scripted_kinds=0, warmup_ticks=240, stocks=0, max_episode_ticks=10800,
               mirror_share_ppm=0,loadout_pool=poolmask%2**31,loadout_pool_hi=poolmask//2**31,loadout_no_dup=0,
               reward_kill_milli=288,reward_timeout_milli=-1000)
    for k, suffix in enumerate(['','_hi','_2','_3']):
        env['training_map_mask'+suffix] = sum(2**j for j in range(31) if k*31+j in MAPS)
    native = dict(env=env,seed=SEED,vec=dict(total_agents=padded,num_buffers=4,num_threads=workers,
                  frozen_bank_pct=(24.000001/144 if f else 8.000001/80),num_frozen_banks=2,primary_rows=48),
                  train=dict(seed=SEED,total_timesteps=c['padded'],replay_ratio=ratio,horizon=128,
                             minibatch_size=12288,adam=2,learning_rate=.00002,gamma=.995,gae_lambda=.9))
    return dict(seed=SEED, workers=workers, historical_every=every, banks=2, team_every=0, scripted_banks=0,
                evaluation_baseline=None,evaluation_baseline_identity=None,init_weights=PARENT,steps=c['game_steps'],
                learner_steps=2457600,training_maps=MAPS,learner_delay_ticks=0,observation_delay_ticks=0,
                episode_ticks=10800, stocks=0,optimizer='muon-adamw',learning_rate_schedule='constant',
                loadouts=dict(mode='pool', pool=ABILITIES, lineups=[],fixed=[2,4,14],set_file=None,no_dup=False,
                              mirror_share=0.0), v4_shape=dict(ablate=112),
                fixes=dict(schedule_steps=245760000,prio_beta_fix=1,v4_full_rows='0'),
                style=dict(sha256=hashof(b'style'),fade_steps=10**18),native=native,
                selfplay=dict(banks=2,seed=SEED,max_size=1,bank_groups=['all','all'],min_games=245760001,
                              snapshot_interval=245760001,opponent_timeout=245760001,
                              native_steps_per_learner_decision=padded/192,historical_games_per_bank=96 if f else 32))


def job(root, arm, seed):
    key = arm.lower()+'_'+str(seed)
    short = seed==SEED
    n = 100 if short else 10000
    c = clocks(arm,n)
    a = root/'native/artifacts/rl'
    train = a/('fm01-canary' if short else 'fm01')/key/'train'
    argv = [str(a/'venv/bin/python'),'-B','-u',str(root/'train/train.py'),'--output',str(train),
            '--game',str(a/'libbopl_sim.so'),'--init-weights',str(a/'fake.bin'),
            '--style',str(root/'styles/offense_kill_12_fast.toml'),'--seed',str(seed),
            '--workers',str(192 if arm=='F' else 128),'--historical-every',str(1 if arm=='F' else 2),
            '--steps',str(n*24576),'--checkpoint-every',str(n*24576),
            *'''--learner-delay 0 --loadout-pool all-1 --banks 2 --buffers 4 --horizon 128 --schedule-steps 245760000
             --metrics-every 2457600 --snapshot-interval 245760001 --opponent-timeout 245760001 --min-games 245760001
             --opponents self --pool-size 1 --training-maps training-111 --episode-ticks 10800 --stocks 0
             --v4-ablate 112 --v4-full-rows 0 --v4-row-budget 6,12,18,8 --minibatch-div 2 --no-eval --no-in-run-rating
             --learner-passes 1 --ema-decay 0 --optimizer muon-adamw --learning-rate 2e-5 --gamma .995 --gae-lambda .9
             --reward-kill .2883693237829292 --reward-timeout -1 --style-fade-steps 1000000000000000000'''.split()]
    return dict(name=key,arm=arm,seed=seed,updates=n,clocks=c,parent=PARENT,argv=argv,
                initial=str(train/'checkpoints/policy-000000000.bin'),
                endpoint=str(train/'checkpoints'/('policy-%09d.bin'%c['game_steps'])),
                config_sha256=hashof(config(arm)) if short else '0'*64)


def fake_checkpoint(path, cfg, arm, final):
    step = clocks(arm,100 if final else 0)
    with path.open('wb') as f:
        f.truncate(4*N)
        if final:
            f.seek(4*2011392)
            f.write(struct.pack('<f',1 if arm=='F' else 2)*(N-2011392))
    digest = hashof(path.read_bytes())
    meta = dict(schema=1,backend='pufferlib-native',architecture='bopl-v4-mingru',precision='float32',
                hidden=512,num_layers=1,aim_fourier=4,aim_ar=1,v4_shape=dict(ablate=112),obs_size=4836,
                action_sizes=[256,16,5],step_unit='physical_player_decisions',weights_sha256=digest,config=cfg,
                step=step['game_steps'],learner_steps=step['learner_steps'])
    return dict(sha256=digest,metadata_sha256=write(Path(str(path)+'.json'),meta))


def fake_canary(j, allocation):
    arm = j['arm']
    c = j['clocks']
    initial, end = j['initial'],j['endpoint']
    train = Path(end).parents[1]
    p = train.parent
    (train/'checkpoints').mkdir(parents=True)
    (train/'pool').mkdir()
    marker = write(p/'attempt.json',dict(stage='canary',key=p.name,allocation=allocation))
    cfg = config(arm)
    first = fake_checkpoint(Path(initial),cfg,arm,False)
    cfg.update(evaluation_baseline=initial,evaluation_baseline_identity=first)
    last = fake_checkpoint(Path(end),cfg,arm,True)
    write(train/'config.json',cfg)
    (train/'style.bin').write_bytes(b'style')
    (train/'pool.jsonl').touch()
    shape = '96 of 144' if arm=='F' else '64 of 80'
    (p/'train.log').write_text(f'bopl batched rollout forward: 3 groups, {shape} rows per buffer, '
       'H=512, layers=1, zero_copy=0 (actions 0), tf32=0, bf16=0, sparse_obs=1\n'
       'policy v4/v5 chain packed observation rows memcpys captured in the graph\n'
       'v4 train graph: slot 0\nv4 train graph: slot 1\nEffective loadouts: '+json.dumps(cfg['loadouts'])+'\n')
    exposure, lines, banks = trace(p,arm)
    write(p/'witness.json',dict(loads=[initial,initial],updates=100,exposure=exposure))
    (train/'metrics.jsonl').write_bytes(b''.join(map(enc,metrics(arm,lines,banks))))
    packed = pack(p/'packing.bin')
    momentum = train/'pool'/('momentum-%09d.bin'%c['game_steps'])
    with momentum.open('wb') as f:
        f.seek(12*N)
        f.write(struct.pack('<f',200))
    cur = lines[-1]
    status = dict(status='complete',checkpoint=end,matches=cur['matches'],step=c['game_steps'],learner_steps=2457600,
                  target_steps=c['game_steps'], target_learner_steps=2457600,elapsed=101)
    for name in ('result.json','status.json'):
        write(train/name,status)
    pair = banks[-1]
    limit = 737280003 if arm=='F' else 409600002
    bank = dict(group='all',cur_opp_path=initial,pending_opp_path=None,opp_started_step=0,
                num_hist_envs=96 if arm=='F' else 32,epoch_armed=0,last_score_at_swap=0.0,last_epochs_to_align=0)
    state = dict(schema=1,checkpoint=end,momentum=str(momentum),global_step=c['padded'],update_index=100,
                 counts=dict(cur,telemetry=[0]*12+[cur['learner_terminals'],0,0,0]),
                 ledger={initial:dict(name='self@0',games=sum(pair),wins=sum(x//3 for x in pair),
                                      draws=sum(x//5 for x in pair),step=0,learner_steps=0)},
                 pool=dict(pool=[dict(path=initial,name='self@0',permanent=False)],last_snapshot_step=0,
                           max_size=1,num_banks=2,picks=[],min_games=245760001,snapshot_interval=limit,
                           opp_timeout_steps=limit,banks=[dict(bank,hist_n=x,hist_wins=x//3,hist_draws=x//5) for x in pair]))
    write(train/'pool/state.json',state)
    outputs = {str(k.relative_to(p)):hashof(k.read_bytes()) for k in p.rglob('*')
               if k.is_file() and k.name!='attempt.json' and k.parent.name!='checkpoints'}
    motion = {name:dict(changed=r*512,total=r*512,rows_changed=r,rms=1.0 if arm=='F' else 2.0)
              for name,r in [('buttons',16),('hold',5),('aim',144),('mingru',1536)]}
    motion['changed_hold_indices'] = list(range(5))
    return write(p/'receipt.json',dict(contract_sha256=hashof(j),arm=arm,seed=SEED,updates=100,path=end,
                 initial=first,endpoint=last,outputs=outputs,clocks=c,optimizer_steps=200,matches=cur['matches'],
                 learner_terminals=cur['learner_terminals'],bank_games=pair,self_matches=cur['matches']-sum(pair),
                 elapsed=101,training_elapsed=100,training_learner_sps=24576.0,motion=motion,packing=packed,
                 overflow=[0,0,96,0],attempt_sha256=marker))


class Seals(Scratch):
    def setUp(self):
        super().setUp()
        a = self.root/'native/artifacts/rl'
        self.group = a/'fm01-canary'
        self.group.mkdir(parents=True)
        (self.root/'native/data').mkdir()
        write(self.root/'native/data/map-sets.json',{'training-111': MAPS})
        self.enterContext(patch.multiple(t, ROOT=self.root, A=a, BASE=ZERO))
        sources = {}
        for f in ('train/train.py','train/native_vector.py','train/native_selfplay.py',
                  *('train/research/mix_design/'+s+'.py' for s in ['design','deals','units']),
                  *('train/research/mix_run/'+s+'.py' for s in ['engine','run','study','audit','packing','worker'])):
            (self.root/f).parent.mkdir(exist_ok=True,parents=True)
            (self.root/f).touch()
            sources[f] = hashof(b'')
        upstream = dict(training=t.BR_TRAIN,panel=t.BR_PANEL,closure='1'*64,summary='2'*64)
        models = {k:[hashof(k),'4'*64] for k in ['k2','r2','g27579','g30518','g38969','g30381','g38067','g38683']}
        models['base'] = [ZERO,'9'*64]
        self.proof = dict(upstream,models=models,allocation='5'*64,receipt='6'*64)
        self.spec = dict(protocol='FM01',python=sys.version,panel_design='a'*64,upstream=upstream,sources=sources,
            environment=dict(BOPL_TF32='0',BOPL_TRAIN_BF16='0',BOPL_ROLLOUT_BF16='0',BOPL_RL_FORM_BODY='1',
                             BOPL_RL_ABILITY_SPAWNS='0',BOPL_GPU_SPLIT='0',BOPL_ASYNC='1'),
            canary=[job(self.root,arm,SEED) for arm in 'FM'],
            trials=[job(self.root,arm,seed) for seed,order in [(66883,'FM'),(48118,'FM'),(48985,'MF'),
                    (51512,'FM'),(54837,'MF'),(50977,'MF')] for arm in order])
        self.pin = hashof(self.spec)
        self.alloc = write(self.group/'plan.json',dict(spec=self.spec,pin=self.pin,upstream=self.proof))

    def test_canary_closure(self):
        records = {j['name']:fake_canary(j,self.alloc) for j in self.spec['canary']}
        close = write(self.group/'complete.json',dict(allocation=self.alloc,records=records))
        result,proof = t.group(True,self.pin,self.alloc,close)
        self.assertEqual(proof,self.proof)
        f,m = result['jobs']
        self.assertEqual(f['self_matches'],0)
        self.assertGreater(m['self_matches'],0)
        for row in (f,m):
            self.assertEqual(row['learner_terminals'],2*row['self_matches']+sum(row['bank_games']))
        first = self.group/'f_57135'
        attempt = first/'attempt.json'
        saved = attempt.read_bytes()
        write(attempt,dict(stage='canary',key=first.name,allocation='7'*64))
        with self.assertRaisesRegex(ValueError,'attempt.json'):
            t.group(True,self.pin,self.alloc,close)
        attempt.write_bytes(saved)
        # Re-sign every enclosing hash. Adam step must independently match the optimizer clock.
        opt, = (first/'train/pool').glob('momentum-*.bin')
        change(opt,3*N,0)
        receipt = json.loads((first/'receipt.json').read_bytes())
        receipt['outputs'][str(opt.relative_to(first))] = hashof(opt.read_bytes())
        records[first.name] = write(first/'receipt.json',receipt)
        close = write(self.group/'complete.json',dict(allocation=self.alloc,records=records))
        with self.assertRaisesRegex(ValueError,'optimizer clock'):
            t.group(True,self.pin,self.alloc,close)

    def test_unsealed(self):
        with self.assertRaisesRegex(ValueError,'complete.json'):
            t.group(True,self.pin,self.alloc,'3'*64)
        close = write(self.group/'complete.json',dict(allocation=self.alloc,records={}))
        for pin,alloc,seal,err in [(self.pin,self.alloc,close,'coverage'),('0'*64,self.alloc,close,'spec pin'),
                                  (self.pin,'0'*64,close,'plan.json'),(self.pin,self.alloc,'0'*64,'complete.json'),
                                  (None,self.alloc,close,'SHA-256')]:
            with self.assertRaisesRegex(ValueError,err):
                t.group(True,pin,alloc,seal)
        with self.assertRaisesRegex(ValueError,'duplicate key'):
            t.decode(b'{"a":true,"a":2}')
        with self.assertRaisesRegex(ValueError,'range|compliant'):
            t.decode(b'{"nested":[NaN]}')

    def test_sources_and_assignment(self):
        proof = dict(self.proof,canary='7'*64)
        jobs,_ = t.provenance(self.spec,proof,False,'7'*64)
        self.assertEqual(len(jobs),12)
        with self.assertRaisesRegex(ValueError,'upstream proof'):
            t.provenance(self.spec,proof,False,'6'*64)
        jobs.reverse()
        with self.assertRaisesRegex(ValueError,'name'):
            t.provenance(self.spec,proof,False,'7'*64)
        jobs.reverse()
        argv = jobs[-1]['argv']
        argv.append('--surprise')
        with self.assertRaisesRegex(ValueError,'unmatched command'):
            t.provenance(self.spec,proof,False,'7'*64)
        argv.pop()
        argv[argv.index('--learner-delay')+1] = '9'
        with self.assertRaisesRegex(ValueError,'learner-delay'):
            t.provenance(self.spec,proof,False,'7'*64)
        argv[argv.index('--learner-delay')+1] = '0'
        (self.root/'train/train.py').write_text('changed')
        with self.assertRaisesRegex(ValueError,'source drift'):
            t.provenance(self.spec,proof,False,'7'*64)

    def test_config(self):
        j = self.spec['canary'][1]
        for k,v in [('learner_delay',9),('training_map_mask',0),('loadout_learner_first',1),
                    ('action_repeat',1),('historical_every',1),('mirror_share_ppm',1),('loadout_no_dup',1)]:
            cfg = config('M')
            cfg['native']['env'][k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                t.config(cfg,dict(j,config_sha256=hashof(cfg)),MAPS,{'train/style.bin':hashof(b'style')})


if __name__ == '__main__':
    unittest.main()
