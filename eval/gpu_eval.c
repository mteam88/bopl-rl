/* Continuous-slot native evaluation pool for fast GPU-batched evaluation.
 *
 * Uses train/bopl_puffer.h directly (single source of truth for v4 observations,
 * action masks, hold latching, 9-tick delay, scripted/search bots, and kill credit)
 * and refills each finished slot immediately from an atomic task queue so slow
 * sudden-death games never stall the rest of the batch.
 */
#define _GNU_SOURCE
#include "bopl_puffer.h"
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { GPU_EVAL_SUDDEN = 6960 };

typedef struct {
    uint32_t seed;
    uint32_t map;
    uint32_t max_ticks;
    uint8_t side_a;
    uint8_t kits[6];
    uint8_t bot_kind[2];
    uint8_t bot_level[2];
    uint8_t delay[2];
    uint8_t actflags[2];
    uint8_t pad;
    int32_t ablate[2];
} GpuEvalTask;

typedef struct {
    int32_t task_idx;
    uint32_t ticks;
    uint8_t outcome;             /* 0=b, 1=a, 2=draw */
    uint8_t draw_kind;           /* 0=none, 1=timeout, 2=both-dead, 3=neither-won */
    uint8_t death_code_valid[2]; /* [A, B] */
    uint32_t death_code[2];      /* [A, B] */
    uint32_t deaths[2][4];       /* [A, B] x [environment, opponent, self, other] */
    uint32_t credited[2];        /* [A, B] v4.2 credited kills */
    uint32_t pre_sd_credited[2]; /* [A, B] v4.2 credited kills before tick 6960 */
    uint32_t decisions;
    uint32_t free_decisions[2];    /* [A, B] */
    uint32_t latched_decisions[2]; /* [A, B] */
    uint32_t hold_gt0[2];          /* [A, B] free decisions choosing hold > 0 */
    uint32_t chords[2], starts[2], four_plus[2]; /* applied decisions with chords; per-ability runs started / reaching four decisions */
    uint32_t buttons[2][4];        /* [A, B] x [jump, slot0, slot1, slot2] */
    uint32_t neutral_aim[2];       /* [A, B] aim == 0 */
    uint32_t idle_max_dec[2];      /* [A, B] max consecutive decisions with no ability button */
    uint32_t dist_n;
    uint32_t close_n;
    float dist_sum;
    uint32_t engage_tick; /* first episode tick with dist < 12u, or 0xFFFFFFFF */
} GpuEvalDone;

typedef struct {
    BoplPuffer env;
    float rewards[2];
    float terminals[2];
    int active;
    int task_idx;
    uint8_t side_a;
    uint32_t credited[2];
    uint32_t pre_sd_credited[2];
    uint32_t decisions;
    uint32_t free_decisions[2];
    uint32_t latched_decisions[2];
    uint32_t hold_gt0[2];
    uint32_t chords[2], starts[2], four_plus[2]; /* applied decisions with chords; per-ability runs started / reaching four decisions */
    uint32_t buttons[2][4];
    uint32_t neutral_aim[2];
    uint32_t idle_cur[2];
    uint32_t idle_max[2];
    uint32_t dist_n;
    uint32_t close_n;
    double dist_sum;
    uint32_t engage_tick;
} GpuEvalSlot;

typedef struct {
    int n_slots;
    int n_threads;
    int delay_ticks;
    int n_tasks;
    int next_task;
    GpuEvalTask *tasks;
    GpuEvalSlot *slots;
    float *obs_a;           /* (n_slots, BOPL_OBS_STRIDE) contiguous for participant A */
    float *obs_b;           /* (n_slots, BOPL_OBS_STRIDE) contiguous for participant B */
    unsigned char *mask_a;  /* (n_slots, BOPL_LOGITS) */
    unsigned char *mask_b;  /* (n_slots, BOPL_LOGITS) */
    float *act_a;           /* (n_slots, BOPL_NUM_ATNS) */
    float *act_b;           /* (n_slots, BOPL_NUM_ATNS) */
    uint8_t *active_flags;  /* (n_slots,) */
    uint8_t *side_a_flags;  /* (n_slots,) */
    uint8_t *reset_flags;   /* (n_slots,) */

    /* Persistent pthread worker pool (zero OpenMP clash with PyTorch) */
    pthread_t *workers;
    int n_workers;
    pthread_mutex_t mu;
    pthread_cond_t cv_go;
    pthread_cond_t cv_done;
    int job_gen;
    int job_kind;           /* 0=none, 1=start, 2=step, 3=exit */
    int job_initial;
    int job_cursor;
    int job_pending;
    GpuEvalDone *step_done_out;
    int step_done_count;
    int step_still_active;
} GpuEvalPool;

static void pool_run_start(GpuEvalPool *pool);
static void pool_run_step(GpuEvalPool *pool);

static void *pool_worker_main(void *arg) {
    GpuEvalPool *pool = (GpuEvalPool *)arg;
    int seen_gen = 0;
    for (;;) {
        pthread_mutex_lock(&pool->mu);
        while (pool->job_gen == seen_gen) pthread_cond_wait(&pool->cv_go, &pool->mu);
        seen_gen = pool->job_gen;
        int kind = pool->job_kind;
        pthread_mutex_unlock(&pool->mu);
        if (kind == 3) break;
        if (kind == 1) pool_run_start(pool);
        else if (kind == 2) pool_run_step(pool);
        pthread_mutex_lock(&pool->mu);
        if (--pool->job_pending == 0) pthread_cond_signal(&pool->cv_done);
        pthread_mutex_unlock(&pool->mu);
    }
    return NULL;
}

static void pool_dispatch(GpuEvalPool *pool, int kind) {
    if (pool->n_workers <= 0) {
        if (kind == 1) pool_run_start(pool);
        else if (kind == 2) pool_run_step(pool);
        return;
    }
    pthread_mutex_lock(&pool->mu);
    pool->job_kind = kind;
    pool->job_cursor = 0;
    pool->job_pending = pool->n_workers;
    pool->job_gen++;
    pthread_cond_broadcast(&pool->cv_go);
    pthread_mutex_unlock(&pool->mu);

    /* Main thread also participates as worker #0 */
    if (kind == 1) pool_run_start(pool);
    else if (kind == 2) pool_run_step(pool);

    pthread_mutex_lock(&pool->mu);
    while (pool->job_pending > 0) pthread_cond_wait(&pool->cv_done, &pool->mu);
    pthread_mutex_unlock(&pool->mu);
}

static void slot_route(GpuEvalPool *pool, int s, int side_a) {
    BoplPuffer *env = &pool->slots[s].env;
    int sa = side_a ? 1 : 0, sb = 1 - sa;
    env->observations = pool->obs_a + (size_t)s * BOPL_OBS_STRIDE;
    env->actions = pool->act_a + (size_t)s * BOPL_NUM_ATNS;
    env->action_mask = pool->mask_a + (size_t)s * BOPL_LOGITS;
    env->rewards = pool->slots[s].rewards;
    env->terminals = pool->slots[s].terminals;
    env->obs_ptr[sa] = pool->obs_a + (size_t)s * BOPL_OBS_STRIDE;
    env->obs_ptr[sb] = pool->obs_b + (size_t)s * BOPL_OBS_STRIDE;
    env->mask_ptr[sa] = pool->mask_a + (size_t)s * BOPL_LOGITS;
    env->mask_ptr[sb] = pool->mask_b + (size_t)s * BOPL_LOGITS;
    env->action_ptr[sa] = pool->act_a + (size_t)s * BOPL_NUM_ATNS;
    env->action_ptr[sb] = pool->act_b + (size_t)s * BOPL_NUM_ATNS;
    env->reward_ptr[0] = env->rewards;
    env->reward_ptr[1] = env->rewards + 1;
    env->terminal_ptr[0] = env->terminals;
    env->terminal_ptr[1] = env->terminals + 1;
    bopl_written_forget(env);
    memset(env->obs_ptr[0], 0, BOPL_OBS_STRIDE * sizeof(float));
    memset(env->obs_ptr[1], 0, BOPL_OBS_STRIDE * sizeof(float));
}

static void slot_start_task(GpuEvalPool *pool, int s, int task_idx) {
    GpuEvalSlot *slot = &pool->slots[s];
    const GpuEvalTask *t = &pool->tasks[task_idx];
    BoplPuffer *env = &slot->env;

    slot->active = 1;
    slot->task_idx = task_idx;
    slot->side_a = t->side_a;
    memset(slot->credited, 0, sizeof(slot->credited));
    memset(slot->pre_sd_credited, 0, sizeof(slot->pre_sd_credited));
    slot->decisions = 0;
    memset(slot->free_decisions, 0, sizeof(slot->free_decisions));
    memset(slot->latched_decisions, 0, sizeof(slot->latched_decisions));
    memset(slot->hold_gt0, 0, sizeof(slot->hold_gt0));
    memset(slot->chords, 0, sizeof(slot->chords));
    memset(slot->starts, 0, sizeof(slot->starts));
    memset(slot->four_plus, 0, sizeof(slot->four_plus));
    memset(slot->buttons, 0, sizeof(slot->buttons));
    memset(slot->neutral_aim, 0, sizeof(slot->neutral_aim));
    memset(slot->idle_cur, 0, sizeof(slot->idle_cur));
    memset(slot->idle_max, 0, sizeof(slot->idle_max));
    slot->dist_n = 0;
    slot->close_n = 0;
    slot->dist_sum = 0.0;
    slot->engage_tick = 0xFFFFFFFFu;

    slot_route(pool, s, t->side_a);
    env->loadout_mode = BOPL_LOADOUT_FIXED;
    env->loadout_pool = 0;
    env->loadout_set_count = 0;
    env->mirror_share_ppm = 0;
    for (int p = 0; p < 2; p++) {
        for (int k = 0; k < 3; k++) {
            env->config.player[p].abilities[k] = t->kits[p * 3 + k];
        }
        env->layout[p] = BOPL4_LAYOUT_VERSION;
        bopl_set_ablate_of(env, p, t->ablate[p]);
        bopl_set_delay_of(env, p, (int)t->delay[p]);
        bopl_set_actflags_of(env, p, (int)t->actflags[p]);
        env->bot_select[p] = t->bot_kind[p];
        env->bot_select_level[p] = t->bot_level[p];
    }
    env->config.max_episode_ticks = t->max_ticks;
    env->rng = t->seed;
    env->config.map = t->map;
    c_reset(env);

    pool->active_flags[s] = 1;
    pool->side_a_flags[s] = t->side_a;
    pool->reset_flags[s] = 1;
}

int gpu_eval_obs_stride(void) { return BOPL_OBS_STRIDE; }
int gpu_eval_mask_size(void) { return BOPL_LOGITS; }
int gpu_eval_num_atns(void) { return BOPL_NUM_ATNS; }
int gpu_eval_task_sizeof(void) { return (int)sizeof(GpuEvalTask); }
int gpu_eval_done_sizeof(void) { return (int)sizeof(GpuEvalDone); }

GpuEvalPool *gpu_eval_open(int n_slots, int n_threads, int delay_ticks) {
    if (n_slots < 1) n_slots = 1;
    if (n_threads < 1) n_threads = 1;
    GpuEvalPool *pool = calloc(1, sizeof(*pool));
    if (!pool) return NULL;
    pool->n_slots = n_slots;
    pool->n_threads = n_threads;
    pool->delay_ticks = delay_ticks;
    pool->slots = calloc((size_t)n_slots, sizeof(GpuEvalSlot));
    pool->obs_a = calloc((size_t)n_slots * BOPL_OBS_STRIDE, sizeof(float));
    pool->obs_b = calloc((size_t)n_slots * BOPL_OBS_STRIDE, sizeof(float));
    pool->mask_a = calloc((size_t)n_slots * BOPL_LOGITS, sizeof(unsigned char));
    pool->mask_b = calloc((size_t)n_slots * BOPL_LOGITS, sizeof(unsigned char));
    pool->act_a = calloc((size_t)n_slots * BOPL_NUM_ATNS, sizeof(float));
    pool->act_b = calloc((size_t)n_slots * BOPL_NUM_ATNS, sizeof(float));
    pool->active_flags = calloc((size_t)n_slots, sizeof(uint8_t));
    pool->side_a_flags = calloc((size_t)n_slots, sizeof(uint8_t));
    pool->reset_flags = calloc((size_t)n_slots, sizeof(uint8_t));
    if (!pool->slots || !pool->obs_a || !pool->obs_b || !pool->mask_a || !pool->mask_b ||
        !pool->act_a || !pool->act_b || !pool->active_flags || !pool->side_a_flags || !pool->reset_flags) {
        abort();
    }
    for (int s = 0; s < n_slots; s++) {
        BoplPuffer *env = &pool->slots[s].env;
        env->players = 2;
        env->num_agents = 2;
        env->repeat = 4;
        env->observation_delay = delay_ticks ? 9 : 0;
        env->no_autoreset = 1;
        env->rng = (uint32_t)(90001 + s);
        env->reward_kill = 0.0f;
        env->reward_timeout = 0.0f;
        env->reward_self_death = 0.0f;
        env->log.observation_overflow = 1.0f; /* suppress per-slot stderr mutex spam */
        bopl_rl_default_config(&env->config, 2);
        env->config.stocks = 0;
        env->config.max_episode_ticks = 10800;
        env->layout[0] = BOPL4_LAYOUT_VERSION;
        env->layout[1] = BOPL4_LAYOUT_VERSION;
        slot_route(pool, s, 0);
        init(env);
    }
    pthread_mutex_init(&pool->mu, NULL);
    pthread_cond_init(&pool->cv_go, NULL);
    pthread_cond_init(&pool->cv_done, NULL);
    pool->n_workers = pool->n_threads > 1 ? pool->n_threads - 1 : 0;
    if (pool->n_workers > 0) {
        pool->workers = calloc((size_t)pool->n_workers, sizeof(pthread_t));
        if (!pool->workers) abort();
        for (int w = 0; w < pool->n_workers; w++) {
            if (pthread_create(&pool->workers[w], NULL, pool_worker_main, pool)) abort();
        }
    }
    return pool;
}

void gpu_eval_close(GpuEvalPool *pool) {
    if (!pool) return;
    if (pool->n_workers > 0) {
        pthread_mutex_lock(&pool->mu);
        pool->job_kind = 3;
        pool->job_gen++;
        pthread_cond_broadcast(&pool->cv_go);
        pthread_mutex_unlock(&pool->mu);
        for (int w = 0; w < pool->n_workers; w++) pthread_join(pool->workers[w], NULL);
        free(pool->workers);
    }
    pthread_cond_destroy(&pool->cv_done);
    pthread_cond_destroy(&pool->cv_go);
    pthread_mutex_destroy(&pool->mu);
    for (int s = 0; s < pool->n_slots; s++) {
        c_close(&pool->slots[s].env);
    }
    free(pool->tasks);
    free(pool->slots);
    free(pool->obs_a);
    free(pool->obs_b);
    free(pool->mask_a);
    free(pool->mask_b);
    free(pool->act_a);
    free(pool->act_b);
    free(pool->active_flags);
    free(pool->side_a_flags);
    free(pool->reset_flags);
    free(pool);
}

float *gpu_eval_obs_a(GpuEvalPool *pool) { return pool->obs_a; }
float *gpu_eval_obs_b(GpuEvalPool *pool) { return pool->obs_b; }
unsigned char *gpu_eval_mask_a(GpuEvalPool *pool) { return pool->mask_a; }
unsigned char *gpu_eval_mask_b(GpuEvalPool *pool) { return pool->mask_b; }
float *gpu_eval_act_a(GpuEvalPool *pool) { return pool->act_a; }
float *gpu_eval_act_b(GpuEvalPool *pool) { return pool->act_b; }
uint8_t *gpu_eval_active(GpuEvalPool *pool) { return pool->active_flags; }
uint8_t *gpu_eval_side_a(GpuEvalPool *pool) { return pool->side_a_flags; }
uint8_t *gpu_eval_resets(GpuEvalPool *pool) { return pool->reset_flags; }

static void pool_run_start(GpuEvalPool *pool) {
    int initial = pool->job_initial;
    for (;;) {
        int s = __atomic_fetch_add(&pool->job_cursor, 1, __ATOMIC_RELAXED);
        if (s >= pool->n_slots) break;
        if (s < initial) {
            slot_start_task(pool, s, s);
        } else {
            pool->slots[s].active = 0;
            pool->active_flags[s] = 0;
            pool->side_a_flags[s] = 0;
            pool->reset_flags[s] = 0;
        }
    }
}

int gpu_eval_start(GpuEvalPool *pool, const GpuEvalTask *tasks, int n_tasks) {
    free(pool->tasks);
    pool->tasks = NULL;
    pool->n_tasks = n_tasks;
    pool->next_task = 0;
    if (n_tasks <= 0) {
        memset(pool->active_flags, 0, (size_t)pool->n_slots);
        memset(pool->reset_flags, 0, (size_t)pool->n_slots);
        return 0;
    }
    pool->tasks = malloc((size_t)n_tasks * sizeof(GpuEvalTask));
    if (!pool->tasks) return -1;
    memcpy(pool->tasks, tasks, (size_t)n_tasks * sizeof(GpuEvalTask));

    int initial = n_tasks < pool->n_slots ? n_tasks : pool->n_slots;
    pool->next_task = initial;
    pool->job_initial = initial;
    pool->job_cursor = 0;
    pool_dispatch(pool, 1);
    return initial;
}

/* Step all active slots once, emit completed games into `done_out` (capacity >= n_slots),
 * and immediately refill finished slots from the remaining task queue.
 * Returns number of active slots remaining after this step (0 means all tasks done). */
static void pool_run_step(GpuEvalPool *pool) {
    int local_active = 0;
    GpuEvalDone *done_out = pool->step_done_out;
    for (;;) {
        int s0 = __atomic_fetch_add(&pool->job_cursor, 4, __ATOMIC_RELAXED);
        if (s0 >= pool->n_slots) break;
        int s1 = s0 + 4 < pool->n_slots ? s0 + 4 : pool->n_slots;
        for (int s = s0; s < s1; s++) {
        GpuEvalSlot *slot = &pool->slots[s];
        pool->reset_flags[s] = 0;
        if (!slot->active) continue;

        BoplPuffer *env = &slot->env;
        int was_latched[2] = { env->hold_left[0] > 0, env->hold_left[1] > 0 };

        c_step(env);

        const BoplRlState *state = bopl_rl_state(env->world);
        uint32_t ticks = state->header.episode_ticks;
        slot->decisions++;

        /* Behavioral telemetry for both seats */
        for (int p = 0; p < 2; p++) {
            if (was_latched[p]) {
                slot->latched_decisions[p]++;
            } else {
                slot->free_decisions[p]++;
                if (env->hold_left[p] > 0) slot->hold_gt0[p]++;
            }
            uint16_t btns = env->held[p];
            unsigned abilities = btns & 14u;
            if (abilities & (abilities - 1)) slot->chords[p]++;
            for (int b = 1; b < 4; b++) {
                if (env->hold_run[p][b] == 1) slot->starts[p]++;
                if (env->hold_run[p][b] == 4) slot->four_plus[p]++;
            }
            for (int b = 0; b < 4; b++) {
                if (btns & (1u << b)) slot->buttons[p][b]++;
            }
            if ((btns & 0xEu) != 0) {
                slot->idle_cur[p] = 0;
            } else {
                slot->idle_cur[p]++;
                if (slot->idle_cur[p] > slot->idle_max[p]) slot->idle_max[p] = slot->idle_cur[p];
            }
            if (env->bot_select[p]) {
                if (env->bots[p].last[0] == 0) slot->neutral_aim[p]++;
            } else {
                if ((int)env->action_ptr[p][0] == 0) slot->neutral_aim[p]++;
            }
        }

        if ((state->players[0].flags & 1u) && (state->players[1].flags & 1u)) {
            double dx = bopl_fix(state->players[0].x) - bopl_fix(state->players[1].x);
            double dy = bopl_fix(state->players[0].y) - bopl_fix(state->players[1].y);
            double d = sqrt(dx * dx + dy * dy);
            slot->dist_sum += d;
            slot->dist_n++;
            if (d < 12.0) {
                slot->close_n++;
                if (slot->engage_tick == 0xFFFFFFFFu) slot->engage_tick = ticks;
            }
        }

        /* Exact v4.2 cast-credit kills from step events (eval/kill_credit.py) */
        uint32_t ecount = 0;
        int support = 0;
        const BoplRlEvent *events = bopl_style_events(env->world, &ecount, &support);
        if (events && ecount > 0) {
            uint32_t id0 = state->players[0].id, id1 = state->players[1].id;
            for (uint32_t e = 0; e < ecount; e++) {
                const BoplRlEvent *ev = &events[e];
                if (ev->kind != BOPL_EVENT_DEATH) continue;
                if (ev->subject != id0 && ev->subject != id1) continue;
                uint32_t who = ev->actor ? ev->actor : ev->creator;
                if (!who || who == 0xFFFFFFFFu || who == ev->subject) continue;
                int killer = (who == id0) ? 0 : (who == id1 ? 1 : -1);
                if (killer >= 0) {
                    slot->credited[killer]++;
                    if (ticks < GPU_EVAL_SUDDEN) slot->pre_sd_credited[killer]++;
                }
            }
        }

        if (state->header.flags & BOPL_RL_TERMINAL) {
            int sa = (int)slot->side_a;
            int sb = 1 - sa;
            int timeout = (state->header.flags & BOPL_RL_TRUNCATED) != 0;
            int a_won = !timeout && ((state->players[sa].flags & 2u) != 0);
            int b_won = !timeout && ((state->players[sb].flags & 2u) != 0);
            uint8_t outcome = (timeout || a_won == b_won) ? 2 : (a_won ? 1 : 0);
            uint8_t draw_kind = 0;
            if (outcome == 2) {
                draw_kind = timeout ? 1 : (a_won ? 2 : 3);
            }

            GpuEvalDone rec;
            memset(&rec, 0, sizeof(rec));
            rec.task_idx = slot->task_idx;
            rec.ticks = ticks;
            rec.outcome = outcome;
            rec.draw_kind = draw_kind;
            int seats[2] = { sa, sb };
            for (int k = 0; k < 2; k++) {
                int p = seats[k];
                const BoplRlTelemetry *tel = &state->telemetry[p];
                rec.deaths[k][0] = tel->deaths_environment;
                rec.deaths[k][1] = tel->deaths_opponent;
                rec.deaths[k][2] = tel->deaths_self;
                rec.deaths[k][3] = tel->deaths_other;
                uint32_t any_d = tel->deaths_environment + tel->deaths_opponent + tel->deaths_self + tel->deaths_other;
                rec.death_code_valid[k] = any_d ? 1 : 0;
                rec.death_code[k] = any_d ? state->players[p].cause_of_death : 0;
                rec.credited[k] = slot->credited[p];
                rec.pre_sd_credited[k] = slot->pre_sd_credited[p];
                rec.free_decisions[k] = slot->free_decisions[p];
                rec.latched_decisions[k] = slot->latched_decisions[p];
                rec.chords[k] = slot->chords[p];
                rec.starts[k] = slot->starts[p];
                rec.four_plus[k] = slot->four_plus[p];
                rec.hold_gt0[k] = slot->hold_gt0[p];
                for (int b = 0; b < 4; b++) rec.buttons[k][b] = slot->buttons[p][b];
                rec.neutral_aim[k] = slot->neutral_aim[p];
                rec.idle_max_dec[k] = slot->idle_max[p];
            }
            rec.decisions = slot->decisions;
            rec.dist_n = slot->dist_n;
            rec.close_n = slot->close_n;
            rec.dist_sum = (float)slot->dist_sum;
            rec.engage_tick = slot->engage_tick;

            int idx = __atomic_fetch_add(&pool->step_done_count, 1, __ATOMIC_RELAXED);
            done_out[idx] = rec;

            /* Immediately claim next task from work queue (zero tail-wait!) */
            int next = __atomic_fetch_add(&pool->next_task, 1, __ATOMIC_RELAXED);
            if (next < pool->n_tasks) {
                slot_start_task(pool, s, next);
                local_active++;
            } else {
                slot->active = 0;
                pool->active_flags[s] = 0;
                pool->side_a_flags[s] = 0;
                pool->reset_flags[s] = 0;
            }
        } else {
            local_active++;
        }
        }
    }
    if (local_active) __atomic_fetch_add(&pool->step_still_active, local_active, __ATOMIC_RELAXED);
}

int gpu_eval_step(GpuEvalPool *pool, GpuEvalDone *done_out, int *done_count_out) {
    pool->step_done_out = done_out;
    pool->step_done_count = 0;
    pool->step_still_active = 0;
    pool->job_cursor = 0;
    pool_dispatch(pool, 2);
    *done_count_out = pool->step_done_count;
    return pool->step_still_active;
}
