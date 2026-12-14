"""CPU-only paired counterfactuals from a recorded prefix. Run with -B on Linux."""
import argparse
from contextlib import ExitStack
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
CPUS = os.sched_getaffinity(0)
for key in list(os.environ):
    if key.startswith(('BOPL_', 'BOPL4_')):
        del os.environ[key]
from train.research.mac_runtime import clock as c
os.sched_setaffinity(0, CPUS)
os.environ.update(BOPL_RL_FORM_BODY='0', BOPL4_ABLATE='112', BOPL_RL_NO_RECORD='1')
import numpy as np
import layout

ART = c.ART
PATHS = dict(parent=ART/'zero_ab/base0_12201/checkpoints/policy-000000000.bin',
             teacher=ART/'ks01/film/train/checkpoints/policy-073728000.bin',
             student=ART/'kc01/round10.bin', d9=c.MODEL)
PROBE = HERE.parent/'consolidate/film.json'
GOLD = json.loads(PROBE.read_text())
GAME, = (g for g in map(json.loads,c.JOURNAL.read_text().splitlines()) if g['round']==1)
FILM = c.JOURNAL.parent/Path(GAME['replay']).name
META, RECORD = c.decode(FILM)
PACKETS = [list(zip(map(int,x['angle']), map(int,x['buttons']))) for x in RECORD[240:]]
LIMIT = 10800
SEED = GAME['seed']
GAMMA = 0x9E3779B97F4A7C15
MASK = (1<<64)-1


def manifest():
    assert GAME['agent_index']==1 and not GAME['failed'] and GAME['warmup_ticks']==240
    for k,key in [('sha256','replay_sha256'), ('catalog','catalog_hash'), ('source','source_hash'),
                  ('level','map'), ('mode','game_mode'), ('stocks','stocks'), ('ticks','level_ticks')]:
        assert META[k]==GAME[key]
    assert [p['abilities'] for p in META['players']]==[[3,2,10],[16,28,14]]
    assert not RECORD['buttons'][:240].any() and not RECORD['angle'][:240].any()
    assert PACKETS[2172][1]==(255,15) and GOLD['shots']['1']['tick']==2172
    for name,digest in GOLD['sha'].items():
        assert c.digest(ROOT/name)==digest, name
    paths = [PROBE, FILM, c.RESEARCH, c.MODEL, ROOT/'train/bopl_agent.c', Path(c.__file__),
             ROOT/'eval/agent_shim.py', ROOT/'eval/replay_data.py', ROOT/'native/fixtures/movement.rep',
             *(Path(str(p)+'.json') for p in PATHS.values())]
    return {**GOLD['sha'], **{str(p.relative_to(ROOT)):c.digest(p) for p in paths}}


def sampler_offset(tmp):
    # A private process-local sampler stream. Use the layout of the pinned shim,
    # and check native RNG values before every write and after each decision.
    exe=tmp/'offset'
    src='#include "bopl_agent.c"\nint main(void){printf("%zu",offsetof(BoplAgent,rng));}\n'
    subprocess.run(['cc','-O0','-Itrain','-Isim/abi','-ffunction-sections','-fdata-sections',
                    '-Wl,--gc-sections','-x','c','-','-lm','-o',str(exe)],input=src.encode(),cwd=ROOT,check=True)
    return int(subprocess.check_output([exe]))


def setup(stack, role, seat, offset):
    path=PATHS[role]
    a=stack.enter_context(c.Agent(path,players=2,player=seat))
    lib=a.lib
    lib.bopl_agent_set_map.argtypes=[C.c_void_p,C.c_uint32]
    lib.bopl_agent_force.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_int]
    lib.bopl_agent_set_map.restype=lib.bopl_agent_force.restype=None
    lib.bopl_agent_forced_fixed.argtypes=[C.c_void_p]
    lib.bopl_agent_set_map(a.handle,META['level'])
    a.reset(SEED)
    assert a.warmup_ticks==240 and a.is_policy and a.id=='policy:'+c.digest(path)
    assert lib.bopl_agent_repeat(a.handle)==4 and a.observation_delay==(9 if role=='d9' else 0)
    a.stream=C.c_uint64.from_address(a.handle+offset)
    assert a.stream.value==7*SEED+seat
    return a


def advance(a, wire, tick, force=None):
    if force is not None:
        assert tick%4==0
        a.lib.bopl_agent_force(a.handle,*force,0)
    status,packet=a.tick(wire)
    assert not status and a.decisions==tick//4+1
    if force is not None:
        assert packet==force and a.decision==(*force,0) and not a.lib.bopl_agent_forced_fixed(a.handle)
        assert a.mask[force[0]] and a.mask[256+force[1]] and a.mask[272]
    return packet


def prefix(world,agents,start,end):
    for t in range(start,end):
        assert not world.ended and world.state.header.episode_ticks==t
        wire=c.state_bytes(world.state)
        for a in agents:
            truth=PACKETS[t][a.player]
            action=advance(a,wire,t,None if t%4 else truth)
            if a.player:
                assert action==truth
        # Both recurrent histories see every true state. The opponent's
        # action-history feature takes the first packet of each repeat.
        world.step(PACKETS[t])


def counts(w):
    # ABI ability_activations[slot]. The Python names are for Dash/Bow/Platform.
    x=w.state.telemetry[1]
    return x.dash_activations,x.bow_activations,x.platform_activations


def rollout(world,agents,start,seed,seq,horizon):
    prev=counts(world)
    events, activations, opening=[],[],[]
    digests=[hashlib.sha256(),hashlib.sha256()]
    for i,a in enumerate(agents):
        assert a.stream.value==7*SEED+i
    for t in range(start,min(start+horizon,LIMIT)):
        assert world.state.header.episode_ticks==t
        wire=c.state_bytes(world.state)
        pair=[]
        j=(t-start)//4
        for i,a in enumerate(agents):
            force=seq[j] if i and j<len(seq) and not t%4 else None
            if not t%4:
                # SplitMix consumes three uniforms even for a singleton mask.
                # Align draws by seat and decision despite forced-action skips.
                base=(7*seed+i+3*j*GAMMA)&MASK
                a.stream.value=base
            act=advance(a,wire,t,force)
            if not t%4:
                assert a.stream.value==(base+(0 if force else 3*GAMMA))&MASK
                digests[i].update(bytes(act))
            elif i and j<len(seq):
                assert act==seq[j]
            pair.append(act)
        if t-start<16 and not t%4:
            opening.append(pair)
        world.step(pair)
        now=counts(world)
        for k,(x,y) in enumerate(zip(prev,now)):
            if y!=x:
                assert y==x+1 and pair[1][1] & (2<<k)
                activations.append([t, (16,28,14)[k]])
        prev=now
        for ev in world.events():
            if ev.kind==1:
                events.append([t,ev.subject,ev.actor,ev.source_ability,ev.cause])
        if world.ended:
            break
    flags=world.state.header.flags
    assert not flags&8
    winner=[i for i,p in enumerate(world.state.players[:2]) if p.flags&2]
    assert len(winner)<=2
    result=('timeout' if flags&2 else ('cut' if not world.ended else
            ('draw' if len(winner)!=1 else ('win' if winner[0] else 'loss'))))
    return dict(seed=seed,start=start,seq=seq,outcome=result,end=t+1,activation=activations,
                deaths=events,opening=opening,action_sha=[h.hexdigest() for h in digests])


def run_jobs(w, agents, start, jobs, workers, tmp, horizon):
    # Copy-on-write snapshot of the in-process Rust world plus both policies.
    assert len(os.listdir('/proc/self/task'))==1
    active={}
    it=iter(enumerate(jobs))
    while True:
        while len(active)<workers:
            item=next(it,None)
            if item is None:
                break
            index,(seed,seq)=item
            assert not any((p/'PAUSE').exists() for p in (ROOT,ART,ART/'kc01',c.JOURNAL.parent,HERE))
            path=tmp/str(index)
            pid=os.fork()
            if not pid:
                try:
                    row=rollout(w,agents,start,seed,seq,horizon)
                    path.write_text(json.dumps(row,separators=(',',':')))
                    os._exit(0)
                except BaseException:
                    traceback.print_exc()
                    os._exit(1)
            active[pid]=path
        if not active:
            break
        pid,status=os.wait()
        if status:
            for other in active:
                if other!=pid:
                    os.waitpid(other,0)
            raise RuntimeError((pid,status))
        path=active.pop(pid)
        print(path.read_text(),flush=True)
        path.unlink()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('plan',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    assert 1<=args.workers<=8
    plan=json.loads(args.plan.read_text())
    hashes=manifest()
    with TemporaryDirectory(dir='/tmp') as folder:
        tmp=Path(folder)
        offset=sampler_offset(tmp)
        for group in plan:
            roles=group['roles']
            with ExitStack() as stack:
                w=stack.enter_context(c.ReplayWorld(META,'/dev/null',limit=LIMIT,warmup_ticks=240,
                                                    game=c.SIMS['q32'],check_identity=False))
                assert w.event_support
                agents=[setup(stack,role,i,offset) for i,role in enumerate(roles)]
                assert len(agents)==2
                last=0
                for case in group['cases']:
                    start=case['start']
                    assert last<=start<len(PACKETS) and start%4==0
                    prefix(w,agents,last,start)
                    last=start
                    print(json.dumps(dict(roles=roles,prefix=start,wire_sha=hashlib.sha256(
                        c.state_bytes(w.state)).hexdigest(),counts=counts(w))),flush=True)
                    jobs=[(s,[tuple(x) for x in seq]) for s in range(*case['seeds']) for seq in case['sequences']]
                    run_jobs(w,agents,start,jobs,args.workers,tmp,case.get('horizon',LIMIT))
                prefix(w,agents,last,len(PACKETS))
                assert w.ended and not w.state.header.flags&10 and w.state.players[0].flags&2
                assert counts(w)==(3,3,0)
    assert hashes==manifest()
    print(json.dumps(dict(complete=True,hashes=hashes,plan_sha=c.digest(args.plan),code_sha=c.digest(Path(__file__)))))

if __name__=='__main__':
    main()
