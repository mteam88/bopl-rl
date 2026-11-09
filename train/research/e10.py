"""E10 coordinator: overlapping EMA gates, degradation stop, then registered 1B anneal.
Never restarts an incomplete training run automatically. All checkpoints retained (~300MB).
Deadline independently enforced by research-e10-hard-stop.timer.
"""
import copy
import datetime
import json
import queue
import subprocess
import threading
import time
from pathlib import Path
from arm import ROOT, Runner, load_arms, init_weights, unit_name, log

DEADLINE = datetime.datetime(2026, 11, 14, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=-5))).timestamp()

def main():
    out, arms = load_arms(ROOT / 'train/research/arms/e10.toml')
    arm = arms[0]
    runner = Runner(out, False)
    arm['dir'].mkdir(parents=True, exist_ok=True)
    run = arm['dir'] / 'constant'
    if run.exists():
        raise SystemExit('Existing E10 run: inspect and reconcile; refusing automatic restart')
    if time.time() >= DEADLINE:
        raise SystemExit('Past hard stop; refusing to start')
    jobs = queue.Queue()
    state = {'best': None, 'bad_gates': 0, 'stop_reason': None, 'gates': [], 'errors': []}
    lock = threading.Lock()
    def persist():
        p = out / 'gates.json'
        temp = p.with_suffix('.tmp')
        temp.write_text(json.dumps(state, indent=2)+'\n')
        temp.replace(p)
    def stop(reason):
        with lock:
            state['stop_reason'] = reason
            persist()
        subprocess.run(['systemctl','--user','kill','--kill-whom=all','--signal=SIGTERM',unit_name(arm,'constant')+'.service'], check=False)
    def evaluate():
        while (item := jobs.get()) is not None:
            step, raw = item
            try:
                gate = copy.deepcopy(arm)
                gate['name'] = f'gate-{step//10**9}b'
                gate['dir'] = out / gate['name']
                gate['dir'].mkdir(exist_ok=True)
                runner.evals(gate, {'ema': raw.with_name(raw.stem+'-ema.bin')})
                row = json.loads((gate['dir']/'results.json').read_text())['endpoints']['ema']
                score = row['panel']['score']
                with lock:
                    best = state['best']
                    state['bad_gates'] = state['bad_gates']+1 if best and score < best['score']-.03 else 0
                    record = dict(step=step, raw=str(raw), score=score, results=str(gate['dir']/'results.json'))
                    state['gates'].append(record)
                    if best is None or score > best['score']:
                        state['best'] = record
                    degraded = state['bad_gates'] >= 2
                    persist()
                if degraded:
                    stop('two consecutive EMA gates >0.03 below best')
            except Exception as exc:
                with lock:
                    state['errors'].append(str(exc)); persist()
                log(f'GATE ERROR: {exc}')
    worker = threading.Thread(target=evaluate)
    worker.start()
    errors=[]
    def train():
        try:
            runner.train(arm, 'constant', init_weights(arm['init']))
        except Exception as exc:
            errors.append(str(exc))
    trainer=threading.Thread(target=train)
    trainer.start()
    seen=set()
    while trainer.is_alive():
        for meta in sorted((run/'checkpoints').glob('policy-*.bin.json')):
            if '-ema' in meta.name:
                continue
            try:
                step=json.loads(meta.read_text())['learner_steps']
                gate=step//20_000_000_000
                raw=Path(str(meta)[:-5])
                ema=raw.with_name(raw.stem+'-ema.bin')
                # EMA metadata is written after its weights: it certifies a complete save.
                if gate and gate not in seen and Path(str(ema)+'.json').exists():
                    seen.add(gate); jobs.put((step,raw))
            except (OSError, ValueError, KeyError):
                continue
        if time.time() >= DEADLINE and not state['stop_reason']:
            stop('Nov14 00:00 EST hard stop')
        time.sleep(20)
    trainer.join()
    jobs.put(None); worker.join()
    status=json.loads((run/'status.json').read_text())
    if status['status'] not in ('complete','stopped'):
        raise RuntimeError(f'Unexpected training status {status}; {errors}')
    if status['status']=='stopped' and not state['stop_reason'] and time.time()<DEADLINE:
        raise RuntimeError('Unplanned training stop: inspect before annealing')
    raw=Path(status['checkpoint'])
    if state['stop_reason'] and state['stop_reason'].startswith('two consecutive'):
        raw=Path(state['best']['raw'])
    state['anneal_init']=str(raw)
    with lock: persist()
    annealed=runner.train(arm,'anneal',raw)
    runner.evals(arm, {'anneal':annealed})
    state['status']='anneal complete; release comparison required (no extra training/playtest)'
    with lock: persist()
    log(state['status'])

if __name__=='__main__':
    main()
