"""Check default shadow admission on authentic pre- and post-split archives. No launches."""
import ctypes as C
import json
import os
from pathlib import Path

from clock import AGENT, ART, JOURNAL, SIMS, decode, digest


def inspect():
    os.environ.pop('BOPL_AGENT_SHADOW_SOURCE', None)
    os.environ['BOPL_AGENT_SHADOW_LOG'] = '/dev/null'
    lib = C.CDLL(str(AGENT))
    lib.bopl_shadow_open.argtypes = [C.c_char_p, C.c_char_p, C.c_size_t]
    lib.bopl_shadow_open.restype = C.c_void_p
    lib.bopl_shadow_begin.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_uint32]
    lib.bopl_shadow_report.argtypes = [C.c_void_p]
    lib.bopl_shadow_report.restype = C.c_char_p
    lib.bopl_shadow_close.argtypes = [C.c_void_p]
    lib.bopl_shadow_close.restype = None
    sim = SIMS['q32']
    err = C.create_string_buffer(1024)
    shadow = lib.bopl_shadow_open(os.fsencode(sim), err, len(err))
    if not shadow:
        raise RuntimeError(err.value.decode())
    try:
        old = ART / 'human_reps/mac_human/20260911-115452-r0-600.rep'
        games = [old] + [JOURNAL.parent / Path(g['replay']).name
                         for g in map(json.loads, JOURNAL.read_text().splitlines())]
        result = dict(agent=digest(AGENT), q32=digest(sim), probe=digest(Path(__file__)), cases={})
        for replay in games:
            m, _ = decode(replay)
            raw = replay.read_bytes()
            status = lib.bopl_shadow_begin(shadow, raw, len(raw), 240)
            message = lib.bopl_shadow_report(shadow).decode().replace(str(sim), sim.name)
            if status != 1 and not (status == 4 and message.startswith('shadow refused: game source ')):
                raise RuntimeError(message)
            case = result['cases'].setdefault(m['source'], dict(admitted=0, refused=0, example=message, replays={}))
            case['admitted' if status == 1 else 'refused'] += 1
            case['replays'][replay.name] = m['sha256']
        return result
    finally:
        lib.bopl_shadow_close(shadow)


if __name__ == '__main__':
    print(json.dumps(inspect(), indent=2, sort_keys=True))
