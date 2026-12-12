"""Independent endpoint and pairing checks on a completed pilot (no simulator)."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[3]
pilot = json.loads(Path(sys.argv[1]).read_bytes())
for name, digest in pilot['sha256'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest() == digest, name

transitions = Counter()
terminal = observed = no_reward = duplicates = 0
max_error = 0
for g in pilot['games']:
    for r in g['roots']:
        menu = r['menu']
        assert all(any(a[1] in (0, 1) for a in menu[i:i+4]) for i in (0, 4))
        if 'loser' in r['labels']:
            n, d = r['chosen']
            transitions.update((a[0], b[0]) for a, b in zip(r['tested'][n], r['tested'][d]))
        for j, action in enumerate(menu):
            for k in range(j):
                if action == menu[k]:
                    duplicates += 1
                    assert all(r[key][j] == r[key][k] for key in ('ranked', 'tested', 'scores'))
        for (status, kills, ticks, deaths), value in zip(r['ranked'], r['scores']):
            if not status:
                assert ticks == 24 and not kills and not deaths
                no_reward += 1
                continue
            # One-life game. Counters may change on the final tick of the previous
            # decision if the terminal flag follows on tick one of the next decision.
            assert kills <= 1 and deaths <= 1
            terminal += 1
            last = (ticks-1)//4
            outcome = .995**last * (1 if status == 1 else -1)
            events = [last] if ticks <= 4 or ticks%4 != 1 else [last-1, last]
            errors = [abs(outcome + .2883693237829292*(.995**i*kills-.995**j*deaths) - value)
                      for i in events for j in events]
            max_error = max(max_error, min(errors))
            assert min(errors) < 1e-6
            observed += errors[-1] >= 1e-6
print('Duplicated candidate pairs matched:', duplicates)
print('No shaping or terminal:', no_reward, 'terminal:', terminal, 'earlier shaping needed:', observed,
      'max terminal error:', max_error)
print('Losing-seat transitions (native, diverse):', dict(transitions))
