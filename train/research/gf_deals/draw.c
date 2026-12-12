/* Test the mixed SET sampler without a simulator or training runtime. */
#include "bopl_puffer.h"
#include <assert.h>
uint32_t bopl_rl_map_count(const BoplRl *unused) { abort(); }

int main(void) {
    static BoplPuffer base, env;
    base.players=2;
    base.config.slots=3;
    base.loadout_mode=BOPL_LOADOUT_SET;
    base.loadout_set_count=256;
    base.bank_kits=1;
    unsigned seed,n,v;
    assert(scanf("%u %u",&seed,&n)==2);
    for (int i=0;i<111;i++) {
        assert(scanf("%u",&v)==1 && v<124);
        bopl_map_select(&base.training_map_mask,v);
    }
    for (int j=0;j<256;j++) for (int s=0;s<6;s++) {
        assert(scanf("%u",&v)==1 && v>=2 && v<=38);
        base.loadout_set[j][s]=v;
    }
    for (unsigned i=0;i<128;i++) {
        env=base;
        env.banks=i%2 ? 4 : 0;
        env.active_bank=env.banks ? (int)((i/2)%4) : -1;
        env.side_rng=(i*2654435761u)^seed^0x9e3779b9u;
        if (!env.side_rng) env.side_rng=1;
        env.rng=(i^seed)*747796405u+2891336453u;
        for (unsigned j=0;j<n;j++) {
            BoplRlConfig *cfg=j ? &env.spare_config : &env.config;
            if (j) *cfg=env.config;
            bopl_draw_config(&env,cfg);
            uint32_t row[9]={cfg->seed,cfg->map,j ? env.spare_side : env.config_side};
            for (int s=0;s<6;s++) row[s+3]=cfg->player[s/3].abilities[s%3];
            assert(fwrite(row,sizeof(row),1,stdout)==1);
            if (j) { env.config=*cfg; env.pin_config=env.pin_spare; }
        }
    }
}
