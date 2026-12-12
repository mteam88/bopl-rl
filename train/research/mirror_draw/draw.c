/* CPU only. Same option contract as mirror_train/engine.py. No world or policy. */
#include "bopl_puffer.h"
#include <assert.h>

uint32_t bopl_rl_map_count(const BoplRl *unused) { abort(); }

int main(void) {
    static BoplPuffer initial, env;
    unsigned seed, draws, ppm, map;
    assert(scanf("%u %u %u", &seed, &draws, &ppm)==3 && (ppm==0 || ppm==500000));
    initial.players=2;
    initial.config.slots=3;
    /* binding.c defaults; bopl_draw_config replaces every slot. */
    for (int p=0;p<2;p++) {
        initial.config.player[p].abilities[0]=2;
        initial.config.player[p].abilities[1]=4;
        initial.config.player[p].abilities[2]=14;
    }
    initial.bank_kits=1; /* four empty tables, no scripted or pinned opponents */
    initial.loadout_mode=BOPL_LOADOUT_POOL;
    initial.mirror_share_ppm=ppm;
    for (int id=2;id<=38;id++) if (id!=12 && id!=15) initial.loadout_pool|=1ull<<id;
    for (int i=0;i<111;i++) {
        assert(scanf("%u",&map)==1 && map<124);
        bopl_map_select(&initial.training_map_mask,map);
    }
    assert(bopl_loadouts_valid(&initial));
    for (unsigned i=0;i<128;i++) {
        env=initial;
        env.banks=(i%2)?4:0;
        env.active_bank=env.banks?(int)((i/2)%4):-1;
        env.side_rng=(i*2654435761u)^seed^0x9e3779b9u;
        env.rng=(i^seed)*747796405u+2891336453u;
        assert(env.side_rng && env.rng);
        for (unsigned j=0;j<draws;j++) {
            BoplRlConfig *cfg=&env.config;
            bopl_draw_config(&env,cfg);
            assert(!env.pin_config.src && !env.pin_config.bot);
            uint32_t row[9]={cfg->seed,cfg->map,env.config_side};
            for (int p=0;p<2;p++) for (int k=0;k<3;k++) row[3+3*p+k]=cfg->player[p].abilities[k];
            assert(fwrite(row,sizeof(row),1,stdout)==1);
        }
    }
}
