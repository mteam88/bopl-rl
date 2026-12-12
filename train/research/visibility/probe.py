"""Reproduce current v4 observations during two scripted full fades (no policies)."""
import math
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT / 'native/artifacts/rl'
os.environ.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', RAYON_NUM_THREADS='1', BOPL_RL_BACKEND='rust',
                  BOPL_RL_FORM_BODY='1', BOPL_RL_ABILITY_SPAWNS='0', BOPL_RL_NO_RECORD='1',
                  BOPL_QUIET_OVERFLOW='1', BOPL_RESEARCH_LIBRARY=str(ART / 'libbopl_research.so'))
sys.path.insert(0, str(ROOT / 'eval'))
import environment as ne
import layout as L


def probe(caster, kit, fade, hold, stop):
    observer = 1 - caster
    loadouts = dict(fixed=kit, lineups=[], pool=[], mirror_share=0, no_dup=False)
    with ne.Environment(seed=17440071, map_id=0, delay=0, limit=10800, loadouts=loadouts) as env:
        for seat in (0, 1):
            env.set_layout(seat, 4, 112)
            env.set_actflags(seat, 7)
        for decision in range(stop):
            commands = [[0, 0, 0], [0, 0, 0]]
            commands[caster][1] = 2 if decision == fade else 4 if decision >= hold else 0
            env.step(commands)

        state = env.state
        player, anchor = state.players[caster], state.players[observer]
        assert state.header.episode_ticks == 4 * stop and player.flags & 4
        # Fade curve's transparent interval. Not a measurement of rendered pixels.
        assert 1 < player.invisible_time / 2**32 < 4 and player.ability_time / 2**32 > 1
        row = env.rows[observer]
        opp = row[L.V4_OPPONENT_OFFSET:L.V4_PREVIOUS_OFFSET]
        assert not opp[9:12].any() and not opp[16] and not opp[20:].any()
        assert opp[12] and opp[17] and opp[18]
        own = env.rows[caster][L.V4_SELF_OFFSET:L.V4_OPPONENT_OFFSET]
        assert own[12] and own[16] and own[20]  # invisible, spatially known, body present
        slots = row[L.V4_SLOT_OFFSET:L.V4_ENTITY_OFFSET].reshape(-1, L.V4_SLOT_FEATURES)[:12]
        other = slots[(slots[:, 0] == 1) & (slots[:, 1] == 0)]
        assert other[:, L.V4_SLOT_ABILITY_ID].tolist() == kit
        assert not other[:, [11, 12, 14, 16]].any() and other[1, 8] == 1
        if kit[1] == 4:
            assert other[1, 9] == 1 and 0 < other[2, 4] < 1
            detail = f'charge={other[1, 9]:.2f} platform_progress={other[2, 4]:.3f}'
        else:
            entities = row[L.V4_ENTITY_OFFSET:L.V4_SLIME_OFFSET].reshape(-1, L.V4_ENTITY_FEATURES)[:18]
            hits = [i for i, ent in enumerate(entities) if ent[8] and ent[30] and ent[21] * 32 == 18]
            # Compare relative coordinates only. The true position is not fed into the observer.
            dx, dy = (player.x - anchor.x) / 2**32, (player.y - anchor.y) / 2**32
            distances = [math.hypot(float(entities[i, 9]) * 64 - dx,
                                    float(entities[i, 10]) * 64 - dy) for i in hits]
            assert len(hits) == 3 and min(distances) < 1.5 and own[21:23].any()
            detail = f'hitbox_rows={hits} closest_to_body={min(distances):.3f}'
        print(f'caster={caster} tick={4 * stop} other_body=hidden own_body=known '
              f'other_slots={kit} active={kit[1]} {detail}')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        os.environ['TMPDIR'] = tmp
        ne.configure(tmp, ART / 'libbopl_sim.so')
        for seat in (0, 1):
            probe(seat, [19, 4, 14], fade=8, hold=31, stop=48)
            probe(seat, [19, 26, 2], fade=72, hold=84, stop=102)
