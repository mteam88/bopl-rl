/* Offline D0 re-encode of a non-idle seat. Reuse the candidate filter, never
 * the map-0, history-free witness_row or its direct-action mask. */
#include "../public_scene/scene.c"

typedef struct {
    BoplPuffer env;
    float previous[BOPL4_PREVIOUS];
    int seat;
    uint32_t tick;
} Track;

Track *track_new(int seat, int map) {
    if ((unsigned)seat > 1 || (unsigned)map >= 124) return NULL;
    Track *t = calloc(1, sizeof(*t));
    if (!t) return NULL;
    BoplPuffer *env = &t->env;
    t->seat = seat;
    env->players = env->num_agents = env->config.players = 2;
    env->config.max_episode_ticks = 10800;
    env->config.map = map;
    env->layout[seat] = 4;
    bopl_set_ablate_of(env, seat, 112);
    bopl_set_actflags_of(env, seat, 0);
    t->previous[0] = 1;
    for (int h=0; h<BOPL4_HISTORY; h++) t->previous[BOPL_PREVIOUS_FEATURES+BOPL4_HISTORY_FEATURES*h] = 1;
    return t;
}

void track_free(Track *t) { free(t); }

int track_advance(Track *t, int aim, int buttons, int hold) {
    if ((unsigned)aim >= 256 || (unsigned)buttons >= 16 || (unsigned)hold >= BOPL_ACT_HOLD) return -1;
    int seat = t->seat, fresh;
    BoplPuffer *env = &t->env;
    BoplRlAction a = {.angle = aim, .buttons = bopl_latch(env, seat, buttons, hold, &fresh)};
    if (a.buttons != buttons || (!fresh && hold)) return -2;
    env->applied[seat] = a;   /* ray direction during scene construction */
    bopl_previous_action(t->previous, a, env->hold_left[seat], env->hold_run[seat]);
    bopl4_previous_history(t->previous, env->action_history[seat], a);
    t->tick += 4;
    return 0;
}

int track_row(Track *t, const BoplRlState *s, int filter, float *row, unsigned char *mask,
              size_t width, size_t logits) {
    if (!t || s->header.player_count != 2 || s->players[0].team == s->players[1].team ||
        width != BOPL_OBS_STRIDE || logits != BOPL_LOGITS || s->header.episode_ticks != t->tick) return -1;
    int seat = t->seat;
    BoplRlState view = *s;
    memset(view.telemetry, 0, sizeof(view.telemetry));
    int hidden = bopl_spatial_hidden(s, s->players[1-seat].id, s->players[seat].id);
    BoplRlSlime *slimes = NULL;
    BoplRlEntity *entities = NULL;
    if (filter && hidden) {
        slimes = calloc(view.header.slime_count, sizeof(*slimes));
        entities = calloc(view.header.entity_count, sizeof(*entities));
        if ((!slimes && view.header.slime_count) || (!entities && view.header.entity_count)) {
            free(slimes); free(entities); return -2;
        }
        hidden_view(&view, seat, slimes, entities);
    }
    BoplPuffer *env = &t->env;
    env->written_count = env->mask_aim_ready = 0; /* fresh output buffers */
    env->obs_ptr[seat] = row;
    env->mask_ptr[seat] = mask;
    memset(row, 0, width*sizeof(*row));
    bopl4_now_tick = t->tick;
    bopl4_geo_count = 0;
    bopl_encode_v4_row(env, &view, seat, 0);
    memcpy(row+BOPL4_OBS_PREVIOUS_OFFSET, t->previous, sizeof(t->previous));
    bopl4_finish_geo_ext(env); /* recompute after the exact history is restored */
    const BoplRlSlime *bodies[BOPL_MAX_PLAYERS];
    bopl_controlling_bodies(&view, bodies);
    bopl_write_mask_bodies(env, seat, bodies);
    free(slimes); free(entities);
    return hidden;
}
