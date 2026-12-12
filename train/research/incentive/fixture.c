/* Exploratory paired fixture: a synthetic two-player kill with only the
 * attribution path changed. Call once per newly initialized environment. */
#include "paid.c"
int fixture(BoplPuffer *env, int creator_only, float *out) {
    if (pay_style(env)) return -1;
    BoplRlState s=*bopl_rl_state(env->world);
    s.header.episode_ticks=1800;
    s.players[0].kills=!creator_only;
    s.players[1].deaths=1;
    BoplRlEvent ev={.kind=BOPL_EVENT_DEATH, .actor=!creator_only,
        .creator=creator_only, .subject=2, .source_ability=11, .tick=1800};
    BoplCredit extra;
    bopl_credit_from(env,&ev,1,&s,&extra);
    out[0]=env->reward_kill*(bopl_opponent_kills(&s,0)+extra.kills[0]);
    out[1]=bopl_style_reward(env,&s,&ev,1,1,0);
    return 0;
}
