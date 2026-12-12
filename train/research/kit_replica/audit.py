"""CPU-only KX02 independent reconstruction. Read nothing from KX01."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from transfer_audit import audit as a
from defense_audit.audit import canonical, digest, require

KX01 = '130c005317c28cd5795e79733722f51f287fa2af6fba028ea76ed92c768c3a9a'


def grid02(grid):
    for block, tag, kw, rows in grid:
        base = 497000000 + block*1000
        order = a.d.permutation(base ^ 0x5A5A5A5A, 124)
        yield block, tag, dict(kw, seed_base=base), [
            dict(row, seed=base+row['pair'], map=order[row['pair']]) for row in rows]


def audit(pin, rl=a.d.RL):
    folder = rl/'kit_transfer02'
    summary = a.d.record(folder/'summary.json')  # require a completed closure before any raw load
    require(len(pin) == 64 and summary['protocol'] == 'KX02' and summary['pin'] == pin
            and summary['original_pin'] == KX01 and summary['games'] == 17856
            and summary['unit'] == 'map' and summary['unit_order'] == list(range(124))
            and set(summary['panels']) == {'original', 'replace', 'random'}
            and type(summary['transfer']) is bool and summary['checks']
            and len(summary['receipt_sha256']) == 64 and summary['upstream']['gate_sha256'] == a.GATE,
            'not closed')
    paths, training, env, rivals, upstream = a.identities('KX01', rl)
    old = list(a.fixtures('KX01', training))
    # Original output location used as a string in the manifest, never inspected.
    frozen = a.frozen('KX01', rl/'kit_transfer01', paths, training, env, rivals, old)
    require(digest(canonical(frozen)) == KX01, 'original design drift')
    grid = list(grid02(old))
    spec = a.frozen('KX01', folder, paths, training, env, rivals, grid)
    files = HERE/'run.py', HERE/'README.md', HERE.parent/'device_yield/idle.py'
    spec.update(protocol='KX02', original_pin=KX01, amendment={
        str(path.relative_to(a.d.ROOT)): digest(path.read_bytes()) for path in files})
    require(digest(canonical(spec)) == pin, 'amendment drift')
    receipt = a.d.record(folder/'receipt.json')
    require(set(receipt) == {'pin', 'upstream', 'blocks'} and receipt['pin'] == pin
            and canonical(receipt['upstream']) == canonical(upstream)
            and digest(canonical(receipt)) == summary['receipt_sha256'], 'receipt provenance')
    expected = {b[0] for b in a.batches('KX01', grid)}
    require(set(receipt['blocks']) == expected == {p.stem for p in folder.glob('*.jsonl')}, 'inventory')
    report, details, interaction = a.summarize('KX01', grid, paths, receipt['blocks'],
                                               lambda name: (folder/f'{name}.jsonl').read_bytes())
    report.update(protocol='KX02', original_pin=KX01, pin=pin, upstream=upstream,
                  receipt_sha256=digest(canonical(receipt)), audit=json.loads(canonical(spec['audit'])))
    a.d.compare(report, summary)
    require((folder/'summary.json').read_bytes() == canonical(summary), 'closure changed')
    return dict(protocol='KX02', pin=pin, summary_sha256=digest(canonical(summary)),
                receipt_sha256=report['receipt_sha256'], schedule_sha256=spec['schedule_sha256'],
                checks=report['checks'], transfer=report['transfer'], games=17856, worlds=496, maps=124,
                diagnostics=details, random_minus_original_score_lift=interaction)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--closed', required=True, metavar='KX02_PIN')
    print(json.dumps(audit(parser.parse_args().closed), sort_keys=True, indent=2, allow_nan=False))
