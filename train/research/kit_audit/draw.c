/* Standalone reset sampler. Match H01's options; don't open a world or a model. */
#include "bopl_puffer.h"
#include <assert.h>

/* Unused because the training map mask must be nonempty. */
uint32_t bopl_rl_map_count(const BoplRl *unused) { abort(); }

int main(void) {
    static BoplPuffer init_env, env;
    init_env.players=2;
    init_env.config.slots=3;
    init_env.loadout_mode=BOPL_LOADOUT_POOL;
    init_env.loadout_kits_share_ppm=300000;
    init_env.scripted_kinds=0x9900;
    init_env.bank_kits=1;
    bopl_bot_kit[0]=2; bopl_bot_kit[1]=4; bopl_bot_kit[2]=14;
    uint32_t n, value;
    assert(scanf("%u",&n)==1 && n==111);
    while (n--) { assert(scanf("%u",&value)==1 && value<124); bopl_map_select(&init_env.training_map_mask,value); }
    assert(scanf("%u",&n)==1 && n==36);
    while (n--) { assert(scanf("%u",&value)==1 && value<39); init_env.loadout_pool|=1ull<<value; }
    assert(scanf("%u",&n)==1 && n==21);
    init_env.loadout_kit_count=n;
    for (int i=0; i<n; i++) for (int k=0;k<3;k++) {
        assert(scanf("%u",&value)==1 && value>1 && value<39);
        init_env.loadout_kits[i][k]=value;
    }
    unsigned seed, draws;
    assert(scanf("%u %u %f",&seed,&draws,&bopl_scripted_share)==3);
    for (unsigned i=0;i<128;i++) {
        env=init_env;
        /* vecenv.h, binding.c:58-73, bopl_puffer.h:init */
        env.banks=(i%2)?4:0;
        env.active_bank=env.banks?(int)((i/2)%4):-1;
        env.side_rng=(i*2654435761u)^seed^0x9e3779b9u;
        if (!env.side_rng) env.side_rng=1;
        env.rng=(i^seed)*747796405u+2891336453u;
        for (unsigned j=0;j<draws;j++) {
            BoplRlConfig *cfg=&env.config;
            bopl_draw_config(&env,cfg);
            uint32_t row[10]={cfg->seed,cfg->map,env.pin_config.bot,env.banks?env.config_side:2};
            for (int p=0;p<2;p++) for (int k=0;k<3;k++) row[4+3*p+k]=cfg->player[p].abilities[k];
            assert(fwrite(row,sizeof(row),1,stdout)==1);
        }
    }
}
