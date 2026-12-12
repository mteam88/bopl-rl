/* D0 fixed-weight selfplay. Only the sampler, native policy, and world-copy
 * plumbing are reused from bopl_search; there is no search or ranking. */
#include "eval_binding.c"

enum { USED, RESULT, ENDED, TIMEOUT, END_TICK, OVERFLOW, COLS };

/* Exactly three uniforms per seat-decision, irrespective of legality/latches.
 * Tape 0,1 are source; 2,3 are A0,A1; 4,5 are B0,B1; 6,7 are the common suffix. */
static int play(BoplSearch *s, BoplPuffer *e, float *state, uint64_t key, int a, int b,
                int n, int32_t out[COLS], int audit) {
    uint64_t u=key+a, v=key+b, rng[]={bopl_search_mix(&u),bopl_search_mix(&v)};
    int tick=bopl_rl_state(e->world)->header.episode_ticks;
    unsigned long before=research_overflow(e);
    BoplPuffer *copy=s->shadow+1;
    float *hidden=s->roll_state+s->state_floats, *next=s->roll_next;
    size_t bytes=s->state_floats*sizeof(float);
    if (audit) {
        if (bopl_search_shadow_reset(s,copy)) return -1;
        memcpy(hidden,state,bytes);
    }
    for (int i=0; i<n; i++) {
        if (i==8 && a>=2) {
            u=key+6; v=key+7;
            rng[0]=bopl_search_mix(&u); rng[1]=bopl_search_mix(&v);
        }
        uint64_t old[2]={rng[0],rng[1]};
        int combos[BOPL_MAX_PLAYERS]={0};
        bopl_policy_eval_step_raw(s->policy,e->observations,state,s->rows,next);
        bopl_policy_eval_game_logits(s->policy,s->rows,NULL,s->logits);
        for (int p=0; p<2; p++) {
            const float *z=s->logits+p*BOPL_DECODER;
            const uint8_t *m=e->action_mask+p*BOPL_LOGITS;
            combos[p]=bopl_search_sample_head(z+256,m+256,16,rng+p);
        }
        bopl_policy_eval_game_logits(s->policy,s->rows,combos,s->logits);
        for (int p=0; p<2; p++) {
            float *act=e->actions+3*p;
            const float *z=s->logits+p*BOPL_DECODER;
            const uint8_t *m=e->action_mask+p*BOPL_LOGITS;
            for (int j=0; j<BOPL_DECODER; j++) if (!isfinite(z[j])) return -2;
            act[0]=bopl_search_sample_head(z,m,256,rng+p);
            act[1]=combos[p];
            act[2]=bopl_search_sample_head(z+272,m+272,5,rng+p);
            if (rng[p]-old[p]!=3ull*0x9e3779b97f4a7c15ull) return -10;
            if (!m[(int)act[0]] || !m[256+combos[p]] || !m[272+(int)act[2]]) return -3;
        }
        memcpy(state,next,bytes);
        if (audit) {
            bopl_policy_eval_step_raw(s->policy,copy->observations,hidden,s->root_rows,next);
            if (memcmp(state,next,bytes) || memcmp(s->root_rows,s->rows,2*(s->width+1)*sizeof(float))) return -4;
            memcpy(hidden,next,bytes);
            memcpy(copy->actions,e->actions,6*sizeof(float));
            bopl_search_shadow_step(copy);
        }
        c_step(e);
        const BoplRlState *st=bopl_rl_state(e->world);
        if (audit) {
            const BoplRlState *other=bopl_rl_state(copy->world);
            if (memcmp(&st->header,&other->header,sizeof(st->header)) ||
                memcmp(st->players,other->players,2*sizeof(BoplRlPlayer)) ||
                memcmp(e->observations,copy->observations,2*BOPL_OBS_STRIDE*sizeof(float)) ||
                memcmp(e->rewards,copy->rewards,2*sizeof(float)) || memcmp(e->terminals,copy->terminals,2*sizeof(float)) ||
                memcmp(e->action_mask,copy->action_mask,2*BOPL_LOGITS) || research_check(copy)) return -5;
        }
        int done=!!(st->header.flags&BOPL_RL_TERMINAL), now=st->header.episode_ticks;
        if (research_check(e) || (st->header.flags&BOPL_RL_FAILED) || now<=tick+4*i || now>tick+4*(i+1) ||
            (!done && now!=tick+4*(i+1))) return -6;
        if (done || i==n-1) {
            out[USED]=i+1; out[ENDED]=done; out[END_TICK]=now;
            out[TIMEOUT]=!!(st->header.flags&BOPL_RL_TRUNCATED);
            out[RESULT]=done && !out[TIMEOUT] ? !!(st->players[0].flags&2)-!!(st->players[1].flags&2) : 0;
            out[OVERFLOW]=research_overflow(e)-before;
            break;
        }
    }
    return 0;
}

/* A measured block always starts before seeing its original suffix. Continue
 * only the source lane; posterior label is never passed to the policy. */
int rv_block(BoplSearch *s, uint64_t key, int n, int measure, int audit, int32_t out[5][COLS]) {
    if (!s || (key&7) || n<=0 || n>128 || (measure && n!=128) || s->rollouts!=2 || !s->aim_ar ||
        s->players!=2 || s->state_floats!=1024 || s->env->observation_delay || s->env->team_play ||
        s->env->reward_kill!=s->kill || s->env->reward_timeout!=s->timeout || !s->env->no_autoreset ||
        s->env->pack_out || s->env->style || bopl_actflags_of(s->env,0) || bopl_actflags_of(s->env,1) ||
        bopl_rl_state(s->env->world)->header.flags&(BOPL_RL_TERMINAL|BOPL_RL_FAILED)) return -7;
    size_t bytes=s->state_floats*sizeof(float);
    if (measure) {
        if (bopl_search_shadow_reset(s,s->shadow)) return -8;
        memcpy(s->root_next,s->root_state,bytes);
    }
    int rc=play(s,s->env,s->root_state,key,0,1,n,out[0],audit);
    if (rc || !measure) return rc;
    BoplSearch ctx=*s;
    ctx.env=s->shadow;
    for (int j=0; j<4; j++) {
        if (bopl_search_shadow_reset(&ctx,s->shadow+1)) return -9;
        memcpy(s->roll_state,s->root_next,bytes);
        rc=play(&ctx,s->shadow+1,s->roll_state,key,2+(j>>1),4+(j&1),127,out[1+j],0);
        if (rc) return rc;
    }
    return 0;
}
