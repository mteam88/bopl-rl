/* Tests only. Built separately from gate.so. Check the live buffers and
 * replay one trajectory serially, outside bopl_search_round's batched loop. */
#include "bopl_search.h"

static uint64_t digest(uint64_t h, const void *p, size_t n) {
    const unsigned char *buf=p;
    for (size_t i=0; i<n; i++) h=(h^buf[i])*1099511628211ull;
    return h;
}

uint64_t trace_root(const BoplSearch *s) {
    uint64_t h=s->rng;
    h=digest(h,s->root_state,s->state_floats*sizeof(float));
    h=digest(h,s->root_next,s->state_floats*sizeof(float));
    h=digest(h,s->root_logits,2*BOPL_DECODER*sizeof(float));
    h=digest(h,s->root_rows,2*(s->width+1)*sizeof(float));
    h=digest(h,s->root_value,2*sizeof(float));
    return digest(h,&s->root_tick,sizeof(s->root_tick));
}

/* Deliberately vary the live opponent action buffer, then put it back. */
void swap_packet(BoplSearch *s, int other, float *packet) {
    float *p=s->env->actions+other*BOPL_NUM_ATNS;
    for (int i=0; i<3; i++) { float old=p[i]; p[i]=packet[i]; packet[i]=old; }
}

static void sample(BoplSearch *s, BoplPuffer *sh, const float *rows, int p, uint64_t *rng) {
    int combos[BOPL_MAX_PLAYERS]={0};
    const unsigned char *m=sh->action_mask+p*BOPL_LOGITS;
    const float *row=s->logits+p*BOPL_DECODER;
    float *a=sh->actions+3*p;
    bopl_policy_eval_game_logits(s->policy,rows,NULL,s->logits);
    int off=BOPL_ACT_AIM;
    combos[p]=bopl_search_sample_head(row+off,m+off,BOPL_ACT_BUTTONS,rng);
    a[1]=combos[p];
    bopl_policy_eval_game_logits(s->policy,rows,combos,s->logits);
    a[0]=bopl_search_sample_head(row,m,BOPL_ACT_AIM,rng);
    off+=BOPL_ACT_BUTTONS;
    a[2]=bopl_search_sample_head(row+off,m+off,BOPL_ACT_HOLD,rng);
}

static int64_t kills(const BoplPuffer *sh, const BoplRlState *st, int me) {
    return (int64_t)st->players[me].kills-st->telemetry[me].deaths_self+sh->credited_kills[me];
}

/* Trace from simulator counters/flags, NOT sh->rewards, s->cand or round().
 * Columns: kill delta, death delta, flags, mine, theirs, leaf value. */
int trace_one(BoplSearch *s, int me, uint64_t seed, const int32_t *tuple, double (*out)[6]) {
    BoplPuffer *sh=s->shadow;
    if (bopl_search_shadow_reset(s,sh)) return -1;
    float *state=s->roll_state, *next=s->roll_next;
    memcpy(state,s->root_state,s->state_floats*sizeof(float));
    uint64_t rng=bopl_search_mix(&seed)^0xD1B54A32D192ED03ull;
    sample(s,sh,s->root_rows,1-me,&rng);
    for (int j=0; j<3; j++) sh->actions[3*me+j]=tuple[j];
    for (int i=0; i<6; i++) {
        const BoplRlState *st=bopl_rl_state(sh->world);
        int64_t k=kills(sh,st,me), d=st->players[me].deaths;
        bopl_search_shadow_step(sh);
        st=bopl_rl_state(sh->world);
        if (sh->log.game_errors || (st->header.flags&BOPL_RL_FAILED)) return -2;
        out[i][0]=kills(sh,st,me)-k;
        out[i][1]=st->players[me].deaths-d;
        out[i][2]=st->header.flags;
        out[i][3]=!!(st->players[me].flags&2);
        out[i][4]=!!(st->players[1-me].flags&2);
        out[i][5]=0;
        if (st->header.flags&BOPL_RL_TERMINAL) return i+1;
        bopl_policy_eval_step_raw(s->policy,sh->observations,state,s->rows,next);
        if (i==5) {
            bopl_policy_eval_game_logits(s->policy,s->rows,NULL,s->logits);
            out[i][5]=s->logits[me*BOPL_DECODER+BOPL_LOGITS];
        } else {
            sample(s,sh,s->rows,0,&rng);
            sample(s,sh,s->rows,1,&rng);
        }
        float *tmp=state; state=next; next=tmp;
    }
    return 6;
}
