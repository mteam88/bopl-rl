/* CPU-only oracle for deals.stream, using the trainer's actual sampler. */
#include "bopl_puffer.h"
#include <assert.h>

uint32_t bopl_rl_map_count(const BoplRl *unused) { abort(); }

int main(void) {
    static BoplPuffer setup, env;
    unsigned seed, n, ppm;
    assert(scanf("%u %u %u",&seed,&n,&ppm)==3);
    setup.players=2;
    setup.config.slots=3;
    setup.bank_kits=1;
    setup.loadout_mode=BOPL_LOADOUT_POOL;
    setup.mirror_share_ppm=ppm;
    for (int i=0;i<111;i++) {
        unsigned map;
        assert(scanf("%u",&map)==1 && map<124);
        bopl_map_select(&setup.training_map_mask,map);
    }
    for (unsigned k=2;k<=38;k++) if (k!=12 && k!=15) setup.loadout_pool |= 1ull<<k;
    for (unsigned i=0;i<128;i++) {
        env=setup;
        env.banks=i%2?4:0;
        env.active_bank=env.banks?(int)((i/2)%4):-1;
        env.side_rng=(i*2654435761u)^seed^0x9e3779b9u;
        env.rng=(i^seed)*747796405u+2891336453u;
        for (unsigned j=0;j<n;j++) {
            bopl_draw_config(&env,&env.config);
            uint8_t row[8]={env.config.map,env.config_side};
            for (unsigned slot=0;slot<6;slot++) row[2+slot]=env.config.player[slot/3].abilities[slot%3];
            assert(fwrite(row,sizeof(row),1,stdout)==1);
        }
    }
}
