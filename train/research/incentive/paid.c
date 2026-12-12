/* Private measurement binding. Activate the production payment path for both
 * learners; research_step's normal VM tallies use separate history. */
#include "eval_binding.c"

int pay_style(BoplPuffer *env) {
    ResearchStyle *s=&((ResearchEnv*)env)->style;
    if (!s->loaded || env->style || env->banks || env->players!=2 ||
        !bopl_obsfix_of(env,0) || !bopl_obsfix_of(env,1) || bopl_style_scale!=1.0f ||
        env->reward_kill!=0.288f || env->reward_timeout!=-1.0f || env->reward_self_death!=0 ||
        env->repeat!=4 || env->observation_delay!=0 || !s->program.event_only) return -1;
    env->style_slots=calloc(2*(size_t)s->program.hist_floats, sizeof(float));
    if (!env->style_slots) return -2;
    env->style=&s->program;
    return 0;
}

const float *pay_rewards(BoplPuffer *env) { return env->rewards; }
