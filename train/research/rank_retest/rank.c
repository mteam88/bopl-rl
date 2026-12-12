/* Private binding: test two equal-size menus in one common-random-number round.
 * The two raw copies are a built-in check on the pairing, not extra votes. */
#include "../proposals/probe.c"

enum { MENU = 8, WIDTH = 4 };

uint64_t live_hash(BoplSearch *s) {
    uint64_t v = s->rng;
    const unsigned char *bytes = (const unsigned char *)s->root_state;
    for (size_t j=0; j<s->state_floats*sizeof(float); j++) v=(v^bytes[j])*1099511628211ull;
    return v;
}

static int64_t opponent_kills(BoplPuffer *e, int me) {
    return bopl_opponent_kills(bopl_rl_state(e->world),me)+e->credited_kills[me];
}

/* Input contains actions only (no reference mask or realized opponent action).
 * Endpoints per trajectory: status (-1 loss, 1 win, 2 draw, 3 timeout, 0 ongoing),
 * credited opponent kills, elapsed ticks, deaths. Returns terminal count. */
int test_round(BoplSearch *s, int me, const int32_t *menu, uint64_t seed, int n,
               int depth, double *scores, int32_t *end) {
    if (!s->root_valid || s->players!=2 || !s->aim_ar || s->limit || s->rollouts < MENU*n || n<1) return -1;
    uint64_t saved=s->rng;
    int old_depth=s->depth;
    long steps=s->steps_run, forwards=s->forwards_run;
    const unsigned char *m=s->env->action_mask+me*BOPL_LOGITS;
    for (int c=0; c<MENU; c++) {
        int a=menu[3*c], b=menu[3*c+1], h=menu[3*c+2];
        if (a<0 || a>=BOPL_ACT_AIM || !m[a] || b<0 || b>=BOPL_ACT_BUTTONS || !m[BOPL_ACT_AIM+b]
            || h<0 || h>=BOPL_ACT_HOLD || !m[BOPL_ACT_AIM+BOPL_ACT_BUTTONS+h]) return -2;
        s->cand[c]=(BoplSearchCand){.aim=a, .buttons=b, .hold=h, .alive=1};
    }
    int64_t kills=opponent_kills(s->env,me);
    const BoplRlState *before=bopl_rl_state(s->env->world);
    int deaths=before->players[me].deaths, tick=before->header.episode_ticks;
    s->rng=seed; s->cands=MENU; s->depth=depth;
    int used=bopl_search_round(s,me,n);
    s->rng=saved; s->depth=old_depth;
    if (used!=MENU*n) return -3;
    int terminals=0, expected_steps=0;
    for (int c=0; c<MENU; c++) {
        scores[c]=s->cand[c].sum/n;
        if (s->cand[c].visits!=n || !isfinite(scores[c])) return -4;
        for (int i=0; i<n; i++) {
            int r=n*c+i;
            BoplPuffer *sh=s->shadow+r;
            const BoplRlState *st=bopl_rl_state(sh->world);
            uint32_t f=st->header.flags;
            if (research_check(sh) || (f&BOPL_RL_FAILED)) return -5;
            int elapsed=st->header.episode_ticks-tick, done=!!(f&BOPL_RL_TERMINAL);
            if (elapsed<=0 || elapsed>depth*4 || (!done && elapsed!=depth*4)) return -6;
            expected_steps+=(elapsed+3)/4;
            terminals+=done;
            int mine=!!(st->players[me].flags&2), theirs=!!(st->players[1-me].flags&2);
            int32_t *out=end+WIDTH*r;
            out[0]=!done ? 0 : (f&BOPL_RL_TRUNCATED) ? 3 : mine==theirs ? 2 : mine-theirs;
            out[1]=opponent_kills(sh,me)-kills;
            out[2]=elapsed;
            out[3]=st->players[me].deaths-deaths;
            if (out[1]<0 || out[3]<0) return -7;
            if (c==4 && (memcmp(out,end+WIDTH*i,WIDTH*sizeof(int32_t)) || s->roll_rng[i]!=s->roll_rng[r]
                || memcmp(s->roll_state+(size_t)i*s->state_floats,s->roll_state+(size_t)r*s->state_floats,
                          (size_t)s->state_floats*sizeof(float)))) return -8;
        }
    }
    if (scores[0]!=scores[4] || s->steps_run-steps!=expected_steps ||
        s->forwards_run-forwards!=(expected_steps-terminals)*2) return -9;
    return terminals;
}
