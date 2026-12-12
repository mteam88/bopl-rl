/* Private evaluator extension. The handle must belong to this library. */
#define BOPL_PUFFER_RECOVER
#include "eval_binding.c"

/* Preserve the dense evaluator's incremental writer cache (the search helper
 * invalidates it). Only the row pointers move. Never own the style bytecode. */
static int df_copy(ResearchEnv *dst, ResearchEnv *src) {
    BoplPuffer *to=&dst->env, *from=&src->env;
    BoplSearch seed={.env=from, .kill=from->reward_kill, .timeout=from->reward_timeout};
    if (bopl_search_shadow_alloc(to, 2)) return -4;
    if (bopl_search_shadow_reset(&seed, to)) return -5;
    memset(to->bots, 0, sizeof(to->bots)); /* no scripted actors or their borrowed handles */
    memcpy(to->actions, from->actions, 2*BOPL_NUM_ATNS*sizeof(float));
    memcpy(to->rewards, from->rewards, 2*sizeof(float));
    memcpy(to->terminals, from->terminals, 2*sizeof(float));
    for (int i=0; i<from->written_count; i++) {
        const float *row=from->written[i].row;
        if (row!=from->obs_ptr[0] && row!=from->obs_ptr[1]) return -1;
        to->written[i].row=to->obs_ptr[row==from->obs_ptr[1]];
    }
    to->written_count=from->written_count;
    dst->style=src->style;
    size_t bytes=2*(size_t)src->style.program.hist_floats*sizeof(float);
    dst->style.slots=malloc(bytes);
    if (!dst->style.slots) return -4;
    memcpy(dst->style.slots, src->style.slots, bytes);
    return 0;
}

/* A failed shadow step must not leave an armed longjmp or a branch clock in
 * the thread-local writer. Only dense, whole decisions enter this function. */
static int df_step(ResearchEnv *dst, const float *actions) {
    jmp_buf recovery;
    uint32_t tick=bopl4_now_tick;
    bopl_recover_point=&recovery;
    int error;
    if (setjmp(recovery)) error=1;
    else error=0;
    if (!error) research_step(&dst->env, actions);
    bopl_recover_point=NULL;
    bopl4_now_tick=tick;
    bopl4_geo_count=bopl4_pending_count=bopl4_state_count=bopl4_defer=0;
    return error ? -6 : 0;
}

/* Outputs refer only to caller-owned buffers. meta = terminal, elapsed ticks,
 * timeout, increase in observation overflow. Style delta is double, as in
 * style_tallies() after minus before, NOT a float added to native reward. */
int delta_fork_step(ResearchEnv *src, const int32_t *packet, float *rows,
                    unsigned char *mask, float *telemetry, double *bonus, int *meta) {
    if (!src || !packet || !rows || !mask || !telemetry || !bonus || !meta) return -1;
    BoplPuffer *env=&src->env;
    if (src->open || env->players!=2 || env->num_agents!=2 || env->banks || env->team_play ||
        env->observation_delay || env->repeat!=4 || !env->no_autoreset || env->config.stocks ||
        env->bot_select[0] || env->bot_select[1] || env->reward_self_death!=0 ||
        env->scratch || env->pack_out || env->telemetry || env->style || env->style_slots ||
        env->world_opening || env->spare_opening || env->spare || !env->world ||
        bopl_layout_of(env, 0)!=4 || bopl_layout_of(env, 1)!=4 ||
        !src->style.loaded || src->style.program.n_terms!=1 || !src->style.slots ||
        bopl4_defer || bopl4_geo_count || bopl4_pending_count || bopl4_state_count ||
        bopl_recover_point) return -1;
    const BoplRlState *before=research_state(env);
    if (!before || env->failed || research_check(env) ||
        (before->header.flags & (BOPL_RL_FAILED|BOPL_RL_TERMINAL))) return -2;
    const uint32_t tick=before->header.episode_ticks;
    const int offsets[]={0, BOPL_ACT_AIM, BOPL_ACT_AIM+BOPL_ACT_BUTTONS, BOPL_LOGITS};
    float actions[2*BOPL_NUM_ATNS];
    for (int p=0; p<2; p++) for (int h=0; h<BOPL_NUM_ATNS; h++) {
        int i=p*BOPL_NUM_ATNS+h, a=packet[i];
        if (a<0 || a>=offsets[h+1]-offsets[h] || !env->mask_ptr[p][offsets[h]+a]) return -3;
        actions[i]=(float)a;
    }
    ResearchEnv *dst=calloc(1, sizeof(*dst));
    if (!dst) return -4;
    int status=df_copy(dst, src);
    if (!status) status=df_step(dst, actions);
    if (!status) {
        BoplPuffer *sh=&dst->env;
        const BoplRlState *after=research_state(sh);
        if (!after || sh->failed || research_check(sh) || (after->header.flags & BOPL_RL_FAILED) ||
            !dst->style.support || after->header.episode_ticks<=tick || after->header.episode_ticks-tick>4 ||
            (!(after->header.flags & BOPL_RL_TERMINAL) && after->header.episode_ticks-tick!=4)) {
            status=-6;
        } else {
            memcpy(rows, sh->observations, 2*BOPL_OBS_STRIDE*sizeof(float));
            memcpy(mask, sh->action_mask, 2*BOPL_LOGITS);
            memcpy(telemetry, sh->last_telemetry, 2*BOPL_TELEMETRY_SIZE*sizeof(float));
            for (int p=0; p<2; p++) bonus[p]=dst->style.pay[p][0]-src->style.pay[p][0];
            meta[0]=!!(after->header.flags & BOPL_RL_TERMINAL);
            meta[1]=(int)(after->header.episode_ticks-tick);
            meta[2]=!!(after->header.flags & BOPL_RL_TRUNCATED);
            meta[3]=(int)(research_overflow(sh)-research_overflow(env));
        }
    }
    free(dst->style.slots); /* program storage belongs to src */
    bopl_search_shadow_free(&dst->env);
    free(dst);
    return status;
}
