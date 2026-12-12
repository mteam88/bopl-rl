/* CPU fixture like kit_audit/draw.c: exercise the actual SET sampler, not a world. */
#include "bopl_puffer.h"
#include <assert.h>

uint32_t bopl_rl_map_count(const BoplRl *unused) { abort(); }

int main(void) {
    static BoplPuffer env;
    env.players=env.banks=2;
    env.config.slots=3;
    env.loadout_mode=BOPL_LOADOUT_SET;
    env.loadout_learner_first=1;
    env.loadout_set_count=256;
    unsigned seed, draws, value;
    assert(scanf("%u %u", &seed, &draws)==2);
    for (int j=0;j<111;j++) {
        assert(scanf("%u", &value)==1 && value<124);
        bopl_map_select(&env.training_map_mask,value);
    }
    for (int j=0;j<256;j++) for (int s=0;s<6;s++) {
        assert(scanf("%u", &value)==1 && value>=2 && value<=38);
        env.loadout_set[j][s]=value;
    }
    for (unsigned i=0;i<192;i++) {
        env.active_bank=i%2;
        env.side_rng=(i*2654435761u)^seed^0x9e3779b9u;
        if (!env.side_rng) env.side_rng=1;
        env.rng=(i^seed)*747796405u+2891336453u;
        for (unsigned j=0;j<draws;j++) {
            BoplRlConfig *cfg=j ? &env.spare_config : &env.config;
            if (j) *cfg=env.config;
            bopl_draw_config(&env,cfg);
            uint32_t row[9]={cfg->seed,cfg->map,j ? env.spare_side : env.config_side};
            for (int p=0;p<2;p++) for (int s=0;s<3;s++) row[3+3*p+s]=cfg->player[p].abilities[s];
            assert(fwrite(row,sizeof(row),1,stdout)==1);
        }
    }
}
