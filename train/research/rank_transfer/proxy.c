/* Compile INSTEAD of policy_eval.c, not alongside it. Actor-only inference:
 * no world, search handle, opponent packet or RNG at this boundary. */
#include "policy_eval.c"

static int x01_supported(const BoplV4Eval *e) {
    return e && e->hidden == 512 && e->shape.critic_dim == 512 && e->shape.critic_bins == 21 &&
           e->shape.critic_privileged && e->shape.belief_aux && e->belief_b1 && e->belief_b2;
}

/* Immediately after the real forward, BEFORE any shadow forward reuses y.
 * Reads one post-FFN vector and weights, overwrites only decoder scratch. */
int x01_last(void *handle, int side, float *y, float *belief, float *value) {
    BoplPolicyEval *p = handle;
    if (!p || !x01_supported(p->v4) || side < 0 || side >= p->v4->batch || !y || !belief || !value) return -1;
    BoplV4Eval d = *p->v4;
    float b[BOPL4_BELIEF_DIM];
    memcpy(y, d.y + (size_t)side * 512, 512 * sizeof(float));
    bopl_v4_matvec(b, d.belief_b1, y, BOPL4_BELIEF_DIM, 512);
    for (int i = 0; i < BOPL4_BELIEF_DIM; ++i) b[i] = fmaxf(0, b[i]);
    bopl_v4_matvec(belief, d.belief_b2, b, BOPL4_PRIVILEGED, BOPL4_BELIEF_DIM);

    /* Reuse the production distributional value decoder exactly. y is already
     * post-FFN; reduce the discarded actor output to one row-major dot. */
    float synthetic[BOPL4_OBS_SIZE] = {0}, scratch[512], row[2];
    memcpy(synthetic + BOPL4_OBS_PRIVILEGED_OFFSET, belief, BOPL4_PRIVILEGED * sizeof(float));
    d.y = scratch; d.batch = 1; d.shape.ffn_dim = 0; d.skip_value = 0;
    d.width = 1; d.t_actor = NULL;
    bopl_v4_decode(&d, y, synthetic, row);
    *value = row[1];
    return 0;
}

/* Standalone, one actual actor step. Output: original logits + proxy value,
 * next MinGRU state, y[512], belief[48]. Never evaluate a truth critic. */
int x01_step(void *handle, float *obs, const float *state, float *rows, float *next, float *y, float *belief) {
    BoplPolicyEval *p = handle;
    if (!p || !x01_supported(p->v4) || p->v4->batch != 1 || !obs || !state || !rows || !next || !y || !belief) return -1;
    int old = p->v4->skip_value;
    p->v4->skip_value = 1;
    bopl_policy_eval_step_raw(handle, obs, state, rows, next);
    p->v4->skip_value = old;
    return x01_last(p, 0, y, belief, rows + p->width);
}
