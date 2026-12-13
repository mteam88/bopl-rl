"""FM01 last-forward counters. Not a census of both minibatches or writer loss."""
import hashlib
import struct

from response.run import canonical, require

ROW = struct.Struct('<13i')
SAMPLES = 12288
BUDGET = (6, 12, 18, 8)
LIMIT = (6, 24, 48, 32)


def validate(raw):
    require(len(raw) == 13 and all(type(v) is int and v >= 0 for v in raw)
            and raw[8] == SAMPLES and not any(raw[9:]), 'packing counters')
    for dropped, kept, budget, limit in zip(raw[:4], raw[4:8], BUDGET, LIMIT, strict=True):
        demand = kept + dropped
        require(demand <= SAMPLES*limit and kept == min(demand, SAMPLES*budget), 'packing capacity')


def replay(path, updates, metrics):
    require(type(updates) is int and updates > 0 and not path.is_symlink() and path.is_file(), 'packing trace')
    blob = path.read_bytes()
    require(len(blob) == ROW.size*updates, 'packing trace size')
    dropped, kept, peaks, affected = ([0]*4 for _ in range(4))
    lo = hi = events = 0
    by_step = {m['update']: m for m in metrics}
    require(len(by_step) == len(metrics) and set(by_step) == {1, *range(100, updates+1, 100)}, 'packing clocks')
    for n, raw in enumerate(ROW.iter_unpack(blob), 1):
        validate(raw)
        events += any(raw[:4])
        for k in range(4):
            dropped[k] += raw[k]
            kept[k] += raw[4+k]
            peaks[k] = max(peaks[k], raw[k])
            affected[k] += raw[k] > 0
        # Prefix packing consumes at least capacity/48 complete samples
        # before the first missing entity (the capacity is divisible by 48).
        lo += (raw[2]+47)//48
        hi += min(raw[2], SAMPLES - SAMPLES*BUDGET[2]//LIMIT[2])
        if n in by_step:
            m = by_step[n]
            expected = dict(set_rows=[round(x/SAMPLES,3) for x in raw[4:8]], set_overflow=raw[:4],
                            set_overflow_total=dropped, set_overflow_updates=events)
            require(canonical({k:m.get(k) for k in expected}) == canonical(expected)
                    and 'set_cut' not in m and 'set_cut_total' not in m, 'packing metric mismatch')
    return dict(trace_sha256=hashlib.sha256(blob).hexdigest(),
                observed_minibatches=updates, unseen_minibatches=updates, sampled_slots_observed=SAMPLES*updates,
                overflow_updates=events, by_set_updates=affected, retained=kept, dropped=dropped,
                demand=[a+b for a,b in zip(kept,dropped)], peak_dropped=peaks,
                observed_entity_affected_slots_bounds=[lo,hi])
