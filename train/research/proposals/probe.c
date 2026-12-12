/* Private research binding: access native candidate generation without installing
 * a replacement .so or changing production behaviour. */
#include "eval_binding.c"

enum { IID = 0, TOP = 4, DIVERSE = 20, BASE = 24, TAP = 25, TOTAL = 28 };
typedef struct { int32_t aim, buttons, hold, activated; } Proposal;

static Proposal draw(BoplSearch *s, int me, const unsigned char *button_mask, uint64_t *rng) {
    const unsigned char *mask = s->env->action_mask + me * BOPL_LOGITS;
    const float *row = s->root_logits + me * BOPL_DECODER;
    int buttons = bopl_search_sample_head(row+BOPL_ACT_AIM, button_mask, BOPL_ACT_BUTTONS, rng);
    int combos[BOPL_MAX_PLAYERS] = {0};
    combos[me] = buttons;
    bopl_policy_eval_game_logits(s->policy, s->root_rows, combos, s->logits);
    row = s->logits + me * BOPL_DECODER;
    int aim = bopl_search_sample_head(row, mask, BOPL_ACT_AIM, rng);
    int off = BOPL_ACT_AIM+BOPL_ACT_BUTTONS;
    int hold = bopl_search_sample_head(row+off, mask+off, BOPL_ACT_HOLD, rng);
    return (Proposal){aim, buttons, hold, 0};
}

static int earlier(const Proposal *p, int first, int i) {
    for (int j=first; j<i; j++)
        if (p[j].aim==p[i].aim && p[j].buttons==p[i].buttons && p[j].hold==p[i].hold) return j;
    return -1;
}

/* Run only after both raw decisions, before advancing the real world. No new
 * recurrent step. The native candidate heap and logits workspace are scratch. */
int proposal_probe(BoplSearch *s, int me, const float *raw, uint64_t seed, Proposal *p) {
    if (!s->root_valid || s->players!=2 || !s->aim_ar || me<0 || me>1 || s->k!=1) return -1;
    const unsigned char *mask = s->env->action_mask + me * BOPL_LOGITS;
    const unsigned char *buttons = mask + BOPL_ACT_AIM;
    uint64_t saved=s->rng, iid=bopl_search_mix(&seed), diverse=bopl_search_mix(&seed);
    s->rng = bopl_search_mix(&seed);
    int count = bopl_search_candidates(s, me, DIVERSE-TOP);
    s->rng = saved;
    if (count!=DIVERSE-TOP) return -2;
    for (int i=0; i<count; i++) {
        int best=i;
        for (int j=i+1; j<count; j++) if (s->cand[j].gumbel>s->cand[best].gumbel) best=j;
        BoplSearchCand c=s->cand[best];
        s->cand[best]=s->cand[i]; s->cand[i]=c;
        p[TOP+i]=(Proposal){c.aim, c.buttons, c.hold, 0};
        if (earlier(p, TOP, TOP+i)>=0) return -3;
    }
    p[IID]=(Proposal){raw[3*me], raw[3*me+1], raw[3*me+2], 0};
    for (int i=1; i<TOP; i++) p[i]=draw(s, me, buttons, &iid);
    p[BASE]=(Proposal){p[IID].aim, buttons[0]?0:-1, 0, 0};
    int n=DIVERSE;
    for (int slot=0; slot<3; slot++) {
        int bit=2<<slot;
        unsigned char subset[BOPL_ACT_BUTTONS]={0};
        subset[bit]=buttons[bit]; subset[bit+1]=buttons[bit+1];
        if (subset[bit] || subset[bit+1]) p[n++]=draw(s, me, subset, &diverse);
        p[TAP+slot]=(Proposal){p[IID].aim, buttons[bit]?bit:-1, 0, 0};
    }
    for (int i=TOP; n<BASE && i<DIVERSE; i++) {
        p[n]=p[i];
        if (earlier(p, DIVERSE, n)<0) n++;
    }
    if (n!=BASE) return -4;
    const BoplRlTelemetry before=bopl_rl_state(s->env->world)->telemetry[me];
    for (int i=0; i<TOTAL; i++) {
        Proposal *a=p+i;
        if (i>=BASE && a->buttons<0) continue;  /* unavailable reference */
        if (a->aim<0 || a->aim>=BOPL_ACT_AIM || !mask[a->aim] ||
            a->buttons<0 || a->buttons>=BOPL_ACT_BUTTONS || !buttons[a->buttons] ||
            a->hold<0 || a->hold>=BOPL_ACT_HOLD || !buttons[BOPL_ACT_BUTTONS+a->hold]) return -5;
        int j=earlier(p, 0, i);
        if (j>=0) { a->activated=p[j].activated; continue; }
        BoplPuffer *sh=s->shadow;
        if (bopl_search_shadow_reset(s, sh)) return -6;
        memcpy(sh->actions, raw, 6*sizeof(float));
        sh->actions[3*me]=a->aim; sh->actions[3*me+1]=a->buttons; sh->actions[3*me+2]=a->hold;
        bopl_search_shadow_step(sh);
        if (research_check(sh)) return -7;
        const BoplRlTelemetry after=bopl_rl_state(sh->world)->telemetry[me];
        for (int slot=0; slot<3; slot++) {
            if (after.ability_activations[slot]<before.ability_activations[slot]) return -8;
            if (after.ability_activations[slot]>before.ability_activations[slot]) a->activated |= 1<<slot;
        }
    }
    return 0;
}
