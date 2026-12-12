/* A private four-action search on a K=1 handle. The BoplSearch struct is
 * copied by value: only shadow and decoder scratch pointers are written
 * through. The live RNG, candidate heap and decisions are never borrowed. */
#include "eval_binding.c"

enum { TOP_COUNT=16, GATE_COUNT=4 };

static int ready(const BoplSearch *s, int side) {
    if (!s || !s->root_valid || s->players!=2 || side<0 || side>=2 || !s->aim_ar ||
        s->k!=1 || s->n!=1 || s->depth!=6 || s->rollouts!=GATE_COUNT || s->limit ||
        s->gamma!=0.995f || s->kill!=(float)0.2883693237829292 || s->timeout!=-1.0f ||
        !s->env->world || s->env->observation_delay || s->env->team_play) return 0;
    const BoplRlState *st=bopl_rl_state(s->env->world);
    return st && s->root_tick==st->header.tick && !(st->header.flags&(BOPL_RL_TERMINAL|BOPL_RL_FAILED));
}

/* Preserve proposals/probe.c stream order, including the unused iid seed.
 * Rows 0:16 are shared Gumbel proposals. Rows 16:19, when requested, are
 * single-slot draws in slot order, compacted over mask-legal slots only. */
int gate_proposals(const BoplSearch *live, int side, uint64_t seed, int diverse, int32_t (*out)[3]) {
    if (!ready(live,side)) return -1;
    BoplSearch s=*live;
    (void)bopl_search_mix(&seed);
    uint64_t rng=bopl_search_mix(&seed);
    s.rng=bopl_search_mix(&seed);
    if (bopl_search_candidates(&s,side,TOP_COUNT)!=TOP_COUNT) return -2;
    for (int i=0; i<TOP_COUNT; i++) {
        int best=i;
        for (int j=i+1; j<TOP_COUNT; j++) if (s.cand[j].gumbel>s.cand[best].gumbel) best=j;
        BoplSearchCand c=s.cand[best]; s.cand[best]=s.cand[i];
        out[i][0]=c.aim; out[i][1]=c.buttons; out[i][2]=c.hold;
    }
    if (!diverse) return 0;
    const unsigned char *mask=s.env->action_mask+side*BOPL_LOGITS;
    const unsigned char *buttons=mask+BOPL_ACT_AIM;
    const float *root=s.root_logits+side*BOPL_DECODER;
    int n=0;
    for (int bit=2; bit<=8; bit*=2) {
        if (!buttons[bit] && !buttons[bit+1]) continue;
        unsigned char single[BOPL_ACT_BUTTONS]={0};
        single[bit]=buttons[bit]; single[bit+1]=buttons[bit+1];
        int32_t *a=out[TOP_COUNT+n++];
        a[1]=bopl_search_sample_head(root+BOPL_ACT_AIM,single,BOPL_ACT_BUTTONS,&rng);
        int combos[BOPL_MAX_PLAYERS]={0}; combos[side]=a[1];
        bopl_policy_eval_game_logits(s.policy,s.root_rows,combos,s.logits);
        const float *row=s.logits+side*BOPL_DECODER;
        int off=BOPL_ACT_AIM+BOPL_ACT_BUTTONS;
        a[0]=bopl_search_sample_head(row,mask,BOPL_ACT_AIM,&rng);
        a[2]=bopl_search_sample_head(row+off,mask+off,BOPL_ACT_HOLD,&rng);
    }
    return n;
}

/* Returns number of terminal forks, or a negative error. Allow repeated
 * tuples here for permutation/duplication tests; Gate.choose enforces four
 * distinct choices. No opponent action input. */
int gate_rank(BoplSearch *live, int side, uint64_t seed, const int32_t (*menu)[3], double *scores, long *overflow) {
    if (!ready(live,side)) return -1;
    BoplSearch s=*live;
    const unsigned char *mask=s.env->action_mask+side*BOPL_LOGITS;
    for (int i=0; i<GATE_COUNT; i++) {
        int a=menu[i][0], b=menu[i][1], h=menu[i][2];
        if (a<0 || a>=BOPL_ACT_AIM || !mask[a] || b<0 || b>=BOPL_ACT_BUTTONS || !mask[BOPL_ACT_AIM+b] ||
            h<0 || h>=BOPL_ACT_HOLD || !mask[BOPL_ACT_AIM+BOPL_ACT_BUTTONS+h]) return -2;
        s.cand[i]=(BoplSearchCand){.aim=a,.buttons=b,.hold=h,.alive=1};
    }
    s.rng=seed; s.cands=GATE_COUNT;
    int start=bopl_rl_state(s.env->world)->header.episode_ticks;
    if (bopl_search_round(&s,side,1)!=GATE_COUNT) return -3;
    int steps=0, terminals=0;
    *overflow=0;
    for (int i=0; i<GATE_COUNT; i++) {
        BoplPuffer *sh=s.shadow+i;
        const BoplRlState *st=bopl_rl_state(sh->world);
        if (research_check(sh) || (st->header.flags&BOPL_RL_FAILED)) return -4;
        *overflow+=(long)research_overflow(sh)-(long)research_overflow(s.env);
        int elapsed=(int)st->header.episode_ticks-start, done=!!(st->header.flags&BOPL_RL_TERMINAL);
        if (elapsed<=0 || elapsed>4*s.depth || (!done && elapsed!=4*s.depth)) return -5;
        steps+=(elapsed+3)/4; terminals+=done;
        scores[i]=s.cand[i].sum;
        if (s.cand[i].visits!=1 || !isfinite(scores[i])) return -6;
    }
    if (s.rollouts_run-live->rollouts_run!=GATE_COUNT || s.steps_run-live->steps_run!=steps ||
        s.forwards_run-live->forwards_run!=2*(steps-terminals) || *overflow<0) return -7;
    live->rollouts_run=s.rollouts_run; live->steps_run=s.steps_run; live->forwards_run=s.forwards_run;
    live->searched++;
    return terminals;
}
