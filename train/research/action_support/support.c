/* Diagnostic only. Fixed historical states, not forward-simulation of new packets. */
#include "bopl_puffer.h"

int bow_mask(const BoplRlState *s, int seat) {
    const BoplRlPlayer *p = &s->players[seat];
    return bopl_bow_buttons_of(bopl_controlling_slime(s, p->id, bopl_fix(p->x), bopl_fix(p->y)));
}

/* DAG of free choices. Node (t,prev) starts a free decision after buttons prev.
 * Locked decisions lie INSIDE an edge. hold_run>0 depends only on prev, and
 * masking uses the controlling body at t, never the one at the last press. */
int project(int n, const int *cost, const uint8_t *bows, int flags, uint8_t *path) {
    if (n < 1 || n > 100000 || !bopl_actflags_valid(flags)) return -1;
    typedef struct { int value; uint8_t b, h; } Node;
    Node (*dp)[16] = calloc(n+1, sizeof(*dp));
    BoplPuffer *env = calloc(1, sizeof(*env));
    if (!dp || !env) { free(dp); free(env); return -1; }
    bopl_set_actflags_of(env, 0, flags);
    for (int t=n-1; t>=0; --t) {
        int best[16], length[16];
        for (int b=0; b<16; ++b) {
            best[b] = 1<<28;
            int total=0, end=t;
            for (int h=0; h<BOPL_ACT_HOLD; ++h) {
                if (bopl_effective_hold(flags,b,h)!=h) continue;
                while (end<n && end<t+BOPL_HOLD_LENGTHS[h]) total += cost[16*(end++)+b];
                int loss=total + dp[end][b].value;
                if (loss<best[b]) { best[b]=loss; length[b]=h; }
                if (end==n) break;  /* observed prefix of final latch is enough */
            }
        }
        for (int prev=0; prev<16; ++prev) {
            unsigned char mask[BOPL_LOGITS];
            for (int i=0; i<4; ++i) env->hold_run[0][i] = (prev>>i)&1;
            bopl_mask_controls(env,0,mask,bows[t]);
            Node *node = &dp[t][prev];
            node->value = 1<<28;
            for (int b=0; b<16; ++b) if (mask[BOPL_ACT_AIM+b] && best[b]<node->value)
                *node=(Node){best[b],b,length[b]};
        }
    }
    int result=dp[0][0].value;
    memset(env->hold_run,0,sizeof(env->hold_run));
    for (int t=0, prev=0; t<n; ++t) {
        Node pick=env->hold_left[0] ? (Node){0,prev,0} : dp[t][prev];
        unsigned char mask[BOPL_LOGITS];
        bopl_mask_controls(env,0,mask,bows[t]);
        int fresh;
        if (!mask[BOPL_ACT_AIM+pick.b] || !mask[BOPL_ACT_AIM+16+pick.h] ||
            bopl_latch(env,0,pick.b,pick.h,&fresh)!=pick.b) { result=-2; break; }
        prev=path[2*t]=pick.b; path[2*t+1]=pick.h;
    }
    free(env); free(dp);
    return result;
}
