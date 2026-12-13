"""Test a candidate contiguous old archive; never assign a human or infer inclusion."""
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

from check import need, parse, replay_set, sha
from endpoints import guard, LIB, OLD, PREFIX, ROOT


def main():
    guard()
    need(not any(k.startswith('BOPL') for k in os.environ), 'unexpected BOPL setting')
    os.environ.update(BOPL_RESEARCH_LIBRARY=str(LIB))
    sys.path[:0] = [str(ROOT/'eval'), str(ROOT)]
    from replay_data import decode
    app, early = OLD.parent/'mac_app', OLD.parent/'powerspec_old'
    blob = b''.join((OLD/'games.jsonl').read_bytes().splitlines(keepends=True)[:559])
    need(sha(blob) == PREFIX, 'prefix changed')
    records = [parse(row) for row in blob.splitlines()]
    # Cross-check the number in the journal against actual bytes even when no
    # numbered copy survives. A consistent label does not prove index membership.
    by_sha, labels = {}, set()
    for row in records:
        label = int(Path(row['replay_source']).stem)
        meta, _ = decode(OLD/Path(row['replay']).name)
        digest = meta['sha256']
        need(digest == row['replay_sha256'] and digest not in by_sha and label not in labels,
             'ambiguous source number or replay')
        labels.add(label)
        by_sha[digest] = label
    need(not (early/'329.rep').read_bytes().startswith(b'BOPLREP2'), 'check lower boundary')
    def stamp(n):
        return datetime.fromtimestamp((app/f'{n}.rep').stat().st_mtime, timezone.utc).isoformat()
    need(all(stamp(i) <= stamp(i+1) for i in range(611,1304)), 'unordered times')
    counted, shared, remaining = set(), Counter(), Counter()
    for n in range(330,1304):
        guard()
        paths = [p for p in (early/f'{n}.rep', app/f'{n}.rep') if p.is_file()]
        if not paths:
            continue
        need(len(paths) == 1, 'ambiguous numbered archive')
        meta, _ = decode(paths[0])
        digest = meta['sha256']
        need(digest not in counted and (digest in by_sha) == (n in labels), 'duplicate or source conflict')
        counted.add(digest)
        size = len(meta['players'])
        if digest in by_sha:
            need(n == by_sha[digest], 'hash matches different number')
            shared[str(size)] += 1
        else:
            remaining[str(size)] += 1
            if size == 2:
                remaining['duel_any_keyboard'] += any(p['keyboard'] for p in meta['players'])
                remaining['duel_no_active_tick'] += meta['ticks'] <= 240
    inside = {d for d,n in by_sha.items() if 330 <= n <= 1303}
    union = counted | inside
    print(json.dumps(dict(hypothesis='330..1303 inclusive; not an index', numbered_files=len(counted),
                          numbered_sha256=replay_set(counted), shared_by_players=shared,
                          other_numbered=remaining, additional_by_journal_label_only=len(inside-counted),
                          candidate_union_sha256=replay_set(union), unresolved_numbers=974-len(union),
                          last_mtime=stamp(1303), next_mtime=stamp(1304)), sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
