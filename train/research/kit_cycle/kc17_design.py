"""CPU-only KC17 fixtures. No KS10 access, actor loading, reservation or launch."""
import os
from pathlib import Path
import sys
from unittest.mock import patch

import kc12 as runner
from kc12 import gpu, h, need, digest, r, s
from kc09_score import COUNTER, MAPS, ORDERS
import kc11_score

BASE = 652000000
DISPLACED = 653000000
PILOTS = ('founder','ordinary','mixed','standard','kc05','student','prior','previous',
          'higher','original','pair','blend','stdblend')
RIVALS = ('dc','k2')
PAIR = ('mixed','standard')


def main_panel():
    with patch.multiple(runner, BASE=BASE, PILOTS=PILOTS, RIVALS=RIVALS, scoring=kc11_score):
        return runner.scenarios()


def displaced_panel():
    for i, family in enumerate(('roll','bow')):
        enemy = COUNTER[('bow','roll')[i]]
        for block, rival in enumerate(RIVALS):
            seed = DISPLACED+1000*(20*i+block)
            for j, kit in enumerate(ORDERS[family]):
                kw = dict(h.settings('random',seed), pairs=MAPS, n_slots=2*MAPS, swap_kits=False,
                          a_kits=[list(kit)]*MAPS, b_kits=[list(enemy)]*MAPS)
                for actor in PAIR:
                    yield f'{family}_{block}_{j}_{actor}',family,actor,rival,kw


def tasks(panel, count):
    def role(name):
        return dict(kind='model', ablate=s.BITS.get(name,112), actflags=0)
    result = []
    for name, family, actor, rival, kw in panel:
        opts = {key:v for key,v in kw.items() if key not in ('n_slots','n_threads','temp_a','temp_b','use_bf16')}
        _, table = gpu.build_schedule(pa=role(actor),pb=role(rival),**opts)
        result.append([name,family,actor,rival,kw,r.sha256(bytes(table)).hexdigest()])
    need(len(result) == len({x[0] for x in result}) == count, 'coverage')
    return result


def design():
    main = tasks(main_panel(),1456)
    displaced = tasks(displaced_panel(),48)
    def seeds(rows):
        return {x[4]['seed_base']+j for x in rows for j in range(MAPS)}
    a, b = seeds(main), seeds(displaced)
    need(len(a) == 3968 and len(b) == 496 and not a & b, 'worlds')
    return digest(main),digest(displaced)


if __name__ == '__main__':
    need(__debug__ and sys.dont_write_bytecode and Path.cwd() == h.ROOT and Path(sys.prefix) == runner.A/'venv'
         and os.getenv('CUDA_VISIBLE_DEVICES') == '' and os.getenv('NVIDIA_TF32_OVERRIDE') == '0'
         and not any(x.startswith('BOPL') for x in os.environ), 'CPU environment')
    print(*design(), sep='\n')
