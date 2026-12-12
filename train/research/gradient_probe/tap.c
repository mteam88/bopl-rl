/* Private CPU evaluator with a read-only tap immediately after the decoder. */
#include "policy_eval.c"
int gp_read(void *handle, float *h, float *y) {
    BoplPolicyEval *p = handle;
    if (!p || !p->v4 || p->v4->hidden != 512 || p->v4->batch != 2 || p->v4->skip_value) return -1;
    memcpy(h, p->net->mingru->output, 1024 * sizeof(float));
    memcpy(y, p->v4->y, 1024 * sizeof(float));
    return 0;
}
