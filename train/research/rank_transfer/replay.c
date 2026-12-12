/* Audit / teacher only. NOT part of the actor. */
#include "../rank_next/gate.c"
int x01_last(void *, int, float *, float *, float *);

/* Snapshot immediately after Handle.act, before any shadow step.
 * A post-rank call is unsafe because shadow steps reuse the decoder scratch. */
int x01_snapshot(const BoplSearch *s, int side, float *row, float *state, float *y, float *belief) {
    if (!s || !s->root_valid || s->k != 1 || s->hidden != 512 || side < 0 || side >= s->players ||
        s->root_tick != bopl_rl_state(s->env->world)->header.tick) return -1;
    memcpy(row, s->root_rows + (size_t)side*(s->width+1), s->width*sizeof(float));
    for (int i=0; i<s->layers; i++)
        memcpy(state+i*512, s->root_state+(i*s->players+side)*512, 512*sizeof(float));
    return x01_last(s->policy, side, y, belief, row+s->width);
}
