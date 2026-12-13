"""Account for all twelve sealed FM01 jobs after both training verifiers. No panel I/O."""
from hashlib import sha256
import json
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]/'native/artifacts/rl/fm01'
T = '0405733451b4c01356b1cdf86d8fb2f9c8fde49fcbb9059928eae79592e6ccad'


def sealed(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f'changed: {path}')
    return data


def summarize(jobs):
    slots = sum(j['packing']['sampled_slots_observed'] for j in jobs)
    steps = sum(j['clocks']['learner_steps'] for j in jobs)
    seconds = sum(j['training_elapsed'] for j in jobs)
    return dict(learner_steps=steps, training_seconds=seconds, learner_sps=steps/seconds,
                elapsed=sum(j['elapsed'] for j in jobs),
                matches=sum(j['matches'] for j in jobs),
                witnessed=sum(j['witnessed'] for j in jobs),
                historical=sum(sum(j['bank_games']) for j in jobs),
                self_matches=sum(j['self_matches'] for j in jobs),
                terminals=sum(j['learner_terminals'] for j in jobs),
                observed_slots=slots, observed_minibatches=sum(j['updates'] for j in jobs),
                demand_per_slot=sum(j['packing']['demand'][2] for j in jobs)/slots,
                dropped=sum(j['packing']['dropped'][2] for j in jobs),
                peak=max(j['packing']['peak_dropped'][2] for j in jobs),
                affected=sum(j['packing']['overflow_updates'] for j in jobs),
                slot_bounds=[sum(j['packing']['observed_entity_affected_slots_bounds'][i]
                                 for j in jobs) for i in range(2)])


def report():
    full = json.loads(sealed(HERE/'training.json',
        '80faee583f2334abcd3329ec6cde3b6dea532342af3cd1bb9995ba2e2e655692'))['training']
    endpoints = json.loads(sealed(HERE/'endpoints.json',
        '412c3e4f6c9df01b60534a3b529971859533cffb3b66456e3bca49581222463d'))
    closure = json.loads(sealed(ROOT/'complete.json', T))
    if full['closure'] != T or full['allocation'] != closure['allocation']:
        raise ValueError('oracle seal mismatch')
    jobs, demand = {}, {'F': [], 'M': []}
    for audit in full['jobs']:
        arm = audit['arm']
        key = f"{arm.lower()}_{audit['seed']}"
        record = json.loads(sealed(ROOT/key/'receipt.json', closure['records'][key]))
        if key in jobs or record['endpoint'] != endpoints[key] or any(
                audit[k] != record[k] for k in audit.keys() & record.keys()):
            raise ValueError('job mismatch')
        record['witnessed'] = sum(r.get('boundary_witnessed', 0) for r in audit['by_route'].values())
        jobs[key] = record
        data = sealed(ROOT/key/'packing.bin', record['packing']['trace_sha256'])
        # Each demand value describes an entire sampled minibatch before the packing cap.
        needs = [row[2]+row[6] for row in struct.iter_unpack('<13i', data)]
        if (len(needs) != 10000 or sum(needs) != record['packing']['demand'][2]
                or sum(max(n-18*12288, 0) for n in needs) != record['packing']['dropped'][2]):
            raise ValueError('packing mismatch')
        demand[arm].extend(needs)
    if not jobs.keys() == endpoints.keys() == closure['records'].keys() or len(jobs) != 12:
        raise ValueError('incomplete group')
    arms = {}
    for arm, needs in demand.items():
        needs.sort()
        arms[arm] = summarize([j for j in jobs.values() if j['arm'] == arm])
        arms[arm]['nearest_rank_rows_per_slot'] = {
            str(p): needs[len(needs)*p//1000-1]/12288 for p in (500, 950, 990, 999)}
    return dict(closure=T, arms=arms, relative_sps=arms['M']['learner_sps']/arms['F']['learner_sps'],
                by_job={key: summarize([j]) for key, j in jobs.items()})


if __name__ == '__main__':
    print(json.dumps(report(), indent=2, allow_nan=False))
