/* Private CPU replay. Read per-slot activation deltas after exactly one joint
   step. Slot indices correspond to physical side, independent of pilot. */
#include "../../../eval/gpu_eval.c"

int casts(GpuEvalPool *pool, int index, int step, float *out) {
    if (index < 0 || index >= pool->n_slots) return 0;
    GpuEvalSlot *slot = &pool->slots[index];
    if (slot->task_idx != index || slot->decisions != step+1) return 0;
    BoplPuffer *env = &slot->env;
    if (env->telemetry) return 0;
    memcpy(out, env->last_telemetry + slot->side_a*BOPL_TELEMETRY_SIZE, 3*sizeof(float));
    return 1;
}
