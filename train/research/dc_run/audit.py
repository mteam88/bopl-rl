"""Identical checks for short and full G jobs, including offline deal reconstruction."""
import json
from pathlib import Path
import re
import time

import numpy as np

from dc_run import study as s, engine
from mx_clear.check import motion
from response.run import canonical, digest, expect, read, require
from dc_run.study import mx, rsp


def header(path):
    sha = mx.check_log(path)
    text = path.read_text()
    for item in ('policy v4/v5 chain', 'packed observation rows',
                 '3 groups, 96 of 144 rows per buffer, H=512, layers=1, zero_copy=0 (actions 0), tf32=0, bf16=0, sparse_obs=1',
                 'memcpys captured in the graph', 'v4 train graph: slot 0', 'v4 train graph: slot 1'):
        require(item in text, 'missing native startup header: '+item)
    require(not re.search(r'fallback|error|failure|illegal|split',text,re.I),'native failure or fallback')
    return sha


def identity(path, shape, decisions, config):
    meta = Path(str(path)+'.json')
    sha = digest(path)
    data = read(meta)
    expect(data, **shape, schema=1, backend='pufferlib-native', precision='float32',
           step_unit='physical_player_decisions', step=2*decisions, learner_steps=decisions,
           action_sizes=[256,16,5], weights_sha256=sha)
    require(canonical(data['config']) == canonical(config), 'checkpoint config drift')
    return dict(sha256=sha, metadata_sha256=digest(meta))


def initial(spec, job, dest):
    cfg = s.config(job)
    require(mx.checksum(cfg)==spec['configs'][job['name']], 'reference changed')
    require((dest/'lineups.txt').read_bytes()==rsp.table(s.rows(job)), 'table changed')
    root = dest/'train'
    start = root/rsp.INITIAL
    shape = spec['proposal']['trials'][str(job['table_seed'])]['shape']
    base = identity(start,shape,0,cfg)
    require(base['sha256']==spec['proposal']['parent']['sha256'], 'wrong parent')
    cfg.update(evaluation_baseline=str(start), evaluation_baseline_identity=base)
    require(canonical(read(root/'config.json'))==canonical(cfg) and digest(root/'style.bin')==cfg['style']['sha256'],
            'config or style drift')
    return base, cfg, shape


def metric(row,i):
    canonical(row)
    rsp.check_row(row, i*rsp.METRICS or rsp.BATCH)
    require(row['overlap'] is True and 'bank_kits' not in row,'unexpected mode')


def progress(spec,job,dest):
    root = dest/'train'
    last = time.monotonic()
    previous = offset = i = 0
    target = job['updates']*rsp.BATCH
    def check(pid):
        nonlocal last,previous,offset,i
        require(time.monotonic()-last < 600, 'stalled training')
        if (dest/'train.log').stat().st_size:
            mx.check_log(dest/'train.log')
        if (root/'status.json').is_file():
            status = read(root/'status.json')
            step = status['learner_steps']
            expect(status, pid=pid, target_steps=2*target, target_learner_steps=target, step=2*step)
            require(status['status'] in ('starting','running','complete') and previous<=step<=target
                    and step%rsp.BATCH==0, 'invalid progress')
            if step>previous:
                if previous==0:
                    initial(spec,job,dest)
                previous,last = step,time.monotonic()
        if (root/'metrics.jsonl').is_file():
            with (root/'metrics.jsonl').open('rb') as f:
                f.seek(offset)
                while (line := f.readline()).endswith(b'\n'):
                    metric(json.loads(line),i)
                    i,offset = i+1,f.tell()
    return check


def clocks(dest,n,lines):
    # In overlap mode matches/map_matches describe the *trained* rollout.
    # Credit uses _C.log after finishing collection of the *next* one, except
    # on the final update. Test both clocks, not just the endpoint totals.
    require(n >= 100 and n%100 == 0 and len(lines)==1+n//100, 'metric count')
    size = engine.DTYPE.itemsize*engine.FRAME[0]*engine.FRAME[1]
    with (dest/'counts.jsonl').open('rb') as counters, (dest/'deals.bin').open('rb') as trace:
        index = 0
        for i,line in enumerate(lines):
            row = json.loads(line)
            metric(row,i)
            while index <= row['update']:
                counts = json.loads(counters.readline())
                index += 1
            expect(counts, learner_steps=row['learner_steps'], matches=row['matches'], map_matches=row['map_matches'])
            trace.seek(size*min(index,n))
            frame = np.frombuffer(trace.read(size),engine.DTYPE).reshape(engine.FRAME)
            banks = [int((frame[b::2,6]-2).sum()) for b in range(2)]
            require([b['games'] for b in row['pool']['banks']]==banks,'bank clock mismatch')
            expect(row['pool']['pfsp'],games=sum(banks))
        require(index==n+1 and not counters.read(1), 'wrong final clock')
    return row


def receipt(spec,job,dest):
    base,cfg,shape = initial(spec,job,dest)
    n = job['updates']
    decisions = rsp.BATCH*n
    root = dest/'train'
    start = root/rsp.INITIAL
    final = start.parent/f'policy-{2*decisions:09d}.bin'
    require(set(start.parent.iterdir())=={p for f in (start,final) for p in (f,Path(str(f)+'.json'))}, 'checkpoint set')
    endpoint = identity(final,shape,decisions,cfg)
    require(base['sha256'] != endpoint['sha256'], 'unchanged weights')
    changed = motion(start,final)
    status = read(root/'status.json')
    require(status == read(root/'result.json') and status['matches']>0, 'result mismatch')
    expect(status,status='complete',step=2*decisions,learner_steps=decisions,target_steps=2*decisions,
           target_learner_steps=decisions,checkpoint=str(final))
    state = read(root/'pool/state.json')
    expect(state,global_step=3*decisions,update_index=n,checkpoint=str(final))
    games = status['matches']
    expect(state['counts'],learner_steps=decisions,game_steps=2*decisions,opponent_game_decisions=decisions,matches=games)
    maps = state['counts']['map_matches']
    allowed = set(map(str,cfg['training_maps']))
    require(len(allowed)==111 and set(maps)<=allowed and (n==100 or set(maps)==allowed) and sum(maps.values())==games,
            'map exposure')
    pool = state['pool']
    expect(pool,picks=[],num_banks=2,pool=[dict(path=str(start),name='self@0',permanent=False)])
    require(not (root/'pool.jsonl').read_bytes() and list(state['ledger'])==[str(start)] and len(pool['banks'])==2,
            'pool drift')
    for b in pool['banks']:
        expect(b,cur_opp_path=str(start),pending_opp_path=None,group='all',num_hist_envs=96)
    hist = [b['hist_n'] for b in pool['banks']]
    require(min(hist)>0 and sum(hist)==state['ledger'][str(start)]['games']==games,'bank exposure')
    lines = (root/'metrics.jsonl').read_bytes().splitlines()
    row = clocks(dest,n,lines)
    expect(row,matches=games,map_matches=maps)
    expect(row['pool']['pfsp'],games=games)
    require([b['games'] for b in row['pool']['banks']]==hist,'bank totals')
    witness = engine.replay(job,dest)
    expect(witness, loads=[str(start)]*2, updates=n)
    require(sum(sum(pair) for v in witness['exposure'].values() for pair in v)==games,'deal count')
    files = ('status.json','result.json','config.json','pool/state.json','metrics.jsonl','pool.jsonl','style.bin')
    outputs = {'train/'+f:digest(root/f) for f in files}
    outputs.update({f:digest(dest/f) for f in ('deals.bin','counts.jsonl','witness.json','lineups.txt')})
    outputs['train.log'] = header(dest/'train.log')
    return dict(pin=mx.checksum(spec),seed=job['seed'],updates=n,initial=base,endpoint=endpoint,path=str(final),
                outputs=outputs,learner_steps=decisions,physical_steps=2*decisions,padded_steps=3*decisions,
                matches=games,bank_games=hist,motion=changed,overflow=row['set_overflow_total'])
