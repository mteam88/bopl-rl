/* Private CPU probe only. Never link into a game, trainer or scored evaluator.
 * At D0 the world-less shim uses env.repeat only as the decision boundary.
 * Supply each true wire once; never retime the observation or emit a fake tick. */
#include "bopl_agent.c"

int phase_tick(BoplAgent *a, const void *wire, size_t length, BoplRlAction *packet,
               int first, int flags) {
    if (!a || a->members || a->search || !a->is_policy || a->players != 2 ||
        a->delay || a->env.observation_delay || a->repeat != 4 || a->env.repeat != 4 ||
        (flags != 0 && flags != 5) || a->actflags != flags ||
        bopl_actflags_of(&a->env, a->player) != flags || first < 3 || first > 5)
        return -3;
    if (a->decisions == 1) a->env.repeat = first;
    int status = bopl_agent_tick_bytes(a, wire, length, packet);
    a->env.repeat = 4;
    return status;
}

uint64_t phase_rng(const BoplAgent *a) { return a->rng; }
int phase_left(const BoplAgent *a) { return a->env.hold_left[a->player]; }
