/* Header-level pool/seat/D0 oracle; does not instantiate a simulator or a trainer. */
#include "bopl_puffer.h"
#include <assert.h>

uint32_t bopl_rl_map_count(const BoplRl *unused) { abort(); }

int main(void) {
    static BoplPuffer setup, env;
    unsigned seed, workers, every, draws, lo, hi;
    assert(scanf("%u%u%u%u%u%u", &seed, &workers, &every, &draws, &lo, &hi)==6);
    setup.players=2;
    setup.config.slots=3;
    setup.loadout_mode=BOPL_LOADOUT_POOL;
    setup.loadout_pool=lo|((uint64_t)hi<<31);
    setup.observation_delay=9;
    setup.learner_delay=1; /* binding.c: option learner_delay=0 encodes as +1 */
    for (unsigned chunk=0;chunk<4;chunk++) {
        unsigned mask;
        assert(scanf("%u", &mask)==1);
        for (unsigned bit=0;bit<31;bit++) if (mask&(1u<<bit))
            bopl_map_select(&setup.training_map_mask, chunk*31+bit);
    }
    for (unsigned i=0;i<workers;i++) {
        env=setup;
        env.banks=(i+1)%every==0 ? 2 : 0;
        env.active_bank=env.banks ? (int)((i/every)%2) : -1;
        env.side_rng=(i*2654435761u)^seed^0x9e3779b9u;
        env.rng=(i^seed)*747796405u+2891336453u;
        for (unsigned j=0;j<draws;j++) {
            bopl_draw_config(&env,&env.config);
            /* No pinning or learner_first: randomize at activation, not during the draw. */
            if (env.banks) {
                env.side=(int)(bopl_side_random(&env)&1u);
                bopl_bank_delay[env.active_bank]=0;
                assert(bopl_delay_of(&env,1-env.side)==9); /* missing override must be detectable */
                bopl_bank_delay[env.active_bank]=1;
            }
            assert(!bopl_delay_of(&env,0) && !bopl_delay_of(&env,1));
            uint32_t row[9]={env.config.seed,env.config.map,env.side};
            for (unsigned s=0;s<6;s++) row[3+s]=env.config.player[s/3].abilities[s%3];
            assert(fwrite(row,sizeof(row),1,stdout)==1);
        }
    }
}
