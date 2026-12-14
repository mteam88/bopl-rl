/* Read-only tap beside the pinned CPU evaluator. One task per slot.
 * Read both seats by physical index even when the pool has just cleared
 * the terminal slot's public active and side flags. */
#include "../../../eval/gpu_eval.c"

int opening_tap(GpuEvalPool *pool, int t, int after, int32_t *rows) {
    if (pool->n_slots != 248 || pool->n_tasks != 248) return 0;
    for (int i = 0; i < 248; i++) {
        GpuEvalSlot *slot = pool->slots + i;
        BoplPuffer *env = &slot->env;
        int32_t *row = rows + 24*i;
        if (slot->task_idx != i || slot->side_a != i%2 || env->repeat != 4 ||
            env->telemetry || env->config.max_episode_ticks != 10800 ||
            env->config.warmup_ticks != 240 || !env->no_autoreset) return 0;
        if (!after) {
            if (!slot->active) continue;
            const BoplRlState *state = bopl_rl_state(env->world);
            if (slot->decisions != t || state->header.episode_ticks != 4*t) return 0;
            const BoplRlPlayer *self = state->players + slot->side_a;
            const BoplRlSlime *body = bopl_controlling_slime(state, self->id, bopl_fix(self->x), bopl_fix(self->y));
            for (int j=0; j<3; j++) {
                uint32_t flags = body ? body->ability_flags[j] : 0;
                row[6+j] = (flags&1) ? (int)body->abilities[j] : -1;
                row[9+j] = !!(flags&4);
            }
            for (int k=0; k<2; k++) {
                int m = 0;
                for (int b=0; b<16; b++)
                    if (env->mask_ptr[slot->side_a^k][256+b]) m |= 1 << b;
                row[22+k] = m;
            }
        } else if (row[22] >= 0) {
            if (slot->decisions != t+1) return 0;
            for (int k=0; k<2; k++) {
                int p = slot->side_a^k;
                if (env->applied[p].angle != row[3*k] || env->applied[p].buttons != row[3*k+1]) return 0;
                for (int j=0; j<5; j++)
                    row[12+5*k+j] = env->last_telemetry[p*BOPL_TELEMETRY_SIZE+j];
            }
        }
    }
    return 1;
}
