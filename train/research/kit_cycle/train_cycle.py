"""KS02. Restart specialists and the ordinary control from the previous student."""
from pathlib import Path
import os
import random
import signal
import subprocess
import sys
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from kit_school import specialist as k
from kit_school.specialist import br,engine,dc,audit,mx,rsp,design,A,ROOT,PYTHON,require,read,digest,canonical

ENGINE = HERE/'cycle_worker.py'
OUT = A/'ks02'
PARENT = A/'kc01/round10.bin'
IDENTITY = dict(sha256='819c7f521baff6c9c1de83432782d1d77792547e60acc851c2d09a3a1ac25189',
                metadata_sha256='d16269540c71b8682afa4a1498b9a7bc1baa5508ddb6e43b9f99f6bc6bddefbc')
SEAL = '1a5971d956e735559293465471c54b5182750acc269c9ede1b6edd621a6cc3c1'
SEED = 118931
ARMS = dict(film=600,brawl=600,ordinary=1200)
READY = rsp.preflight


def guard():
    k.guard()
    for d in (HERE,OUT,*A.glob('*/'),*OUT.glob('*/')):
        require(not (d/'PAUSE').exists(),'paused '+str(d))


def ready():
    deadline = time.monotonic()+120
    while True:
        guard()
        try:
            return READY()
        except ValueError as exc:
            if not str(exc).startswith(('other GPU compute job','low GPU memory')) or time.monotonic()>deadline:
                raise
            time.sleep(3)


def folder(short):
    require(not short,'one allocation')
    return OUT


def jobs(short):
    if short:
        return []
    group = []
    for name,n in ARMS.items():
        args = rsp.command(SEED,OUT/name,PARENT)
        for flag in ('--steps','--checkpoint-every'):
            args[args.index(flag)+1] = str(n*rsp.BATCH)
        group.append(dict(name=name,seed=SEED,table_seed=rsp.SEEDS[0],updates=n,argv=args))
    return group


def rows(job):
    rival = random.Random('KS02:shared:opponent')
    broad = random.Random('KS02:ordinary')
    brawl = rsp.pins()['kits']['close-brawl']
    table = []
    for i in range(256):
        kit,counter = k.FILM[i%2]
        # Same exact defender column in all arms, including counter-kit exposure.
        y = counter if i<64 else rival.choices(rsp.IDS,k=3)
        x = dict(film=kit,brawl=brawl[i%4],ordinary=broad.choices(rsp.IDS,k=3))[job['name']]
        table.append(x+y)
    random.Random('KS02:permutation').shuffle(table)
    return table


def config(job):
    cfg = read(br.old.reference(job['table_seed']))
    steps = job['updates']*rsp.BATCH
    cfg.update(init_weights=IDENTITY,evaluation_baseline=None,evaluation_baseline_identity=None,
               steps=2*steps,learner_steps=steps)
    cfg['loadouts'].update(lineups=rows(job),set_file=str(OUT/job['name']/'lineups.txt'))
    for part in (cfg,cfg['selfplay'],cfg['native'],cfg['native']['env'],cfg['native']['train']):
        require(part['seed']==job['table_seed'],'reference seed')
        part['seed'] = SEED
    cfg['native']['train']['total_timesteps'] = 3*steps
    return cfg


def spec():
    ref = br.prior()
    require(digest(A/'kc01/complete.json')==SEAL and digest(PARENT)==IDENTITY['sha256'] and
            digest(Path(str(PARENT)+'.json'))==IDENTITY['metadata_sha256'],'student identity')
    files = [Path(m.__file__).resolve() for m in (k,br,engine,dc,audit,mx,rsp)]
    files += [ENGINE,HERE/'train_cycle.py',HERE/'TRAIN.md',rsp.BINDING,rsp.RECORD,rsp.STYLE]
    trials = jobs(False)
    return dict(protocol='KS02',trials=trials,canary=[],environment=rsp.TRAIN_ENV,
                configs={j['name']:design.pin(config(j)) for j in trials},
                tables={j['name']:rows(j) for j in trials},kc01=SEAL,
                sources={str(f.relative_to(ROOT)):digest(f) for f in files},
                proposal=dict(parent=IDENTITY,trials=ref['trials']))


def check_sources(plan):
    require(plan==spec(),'training input drift')


def freeze():
    guard()
    plan = spec()
    result = subprocess.check_output([PYTHON,'-B',ENGINE,'resolve'],timeout=120,
        env=dict(mx.base_env(),**dict(rsp.TRAIN_ENV,CUDA_VISIBLE_DEVICES='')))
    require(result==canonical(plan['configs']),'unmatched config')
    return plan


def main():
    require(__debug__ and sys.dont_write_bytecode and Path.cwd()==ROOT and Path(sys.prefix)==A/'venv'
            and not any(key.startswith('BOPL') for key in os.environ) and os.environ['NVIDIA_TF32_OVERRIDE']=='0',
            'environment')
    plan = freeze()
    pin = mx.checksum(plan)
    if sys.argv[1:]==['check']:
        print(pin)
        return
    def stop(sig,frame):
        raise SystemExit(128+sig)
    signal.signal(signal.SIGTERM,stop)
    study = sys.modules[__name__]
    proof = dict(kc01=SEAL)
    with patch.multiple(dc,s=study,dependencies=lambda spec,short:proof), patch.object(audit,'s',study), \
            patch.object(engine,'s',study), patch.object(rsp,'preflight',ready):
        if sys.argv[1:]==['launch',pin]:
            dc.launch(plan,False)
        else:
            require(sys.argv[1:]==['verify',pin,digest(OUT/'complete.json')],'release pin')
            records = dc.verify_group(plan,False,proof)
            for name,x in records.items():
                print(name,x['learner_steps'],x['matches'],x['overflow'],x['endpoint'])


if __name__=='__main__':
    main()
