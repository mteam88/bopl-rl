/* CPU witness only. Never mutate the simulator or feed these rows to training. */
#include "bopl_puffer.h"

/* The ABI has no attachment graph. This candidate predicate targets the
 * witnessed Drill hitboxes; never discard an independent effect by owner alone. */
static int private_shape(const BoplRlEntity *e, uint32_t rival) {
    const unsigned independent = BOPL_ENTITY_PICKUP | BOPL_ENTITY_PROJECTILE |
        BOPL_ENTITY_SPARK_NODE | BOPL_ENTITY_FLAMMABLE_SMOKE | BOPL_ENTITY_EXPLOSIVE |
        BOPL_ENTITY_DETACHED;
    if (e->owner != rival || (e->flags & independent)) return 0;
    return e->layer == 8 || (e->layer == 18 && (e->flags & BOPL_ENTITY_HITBOX));
}

/* Caller owns the per-observer workspace. Compact before form substitution,
 * controller selection, thinning, top-k, counts, raycasts or geometry. */
static void hidden_view(BoplRlState *view, int seat, BoplRlSlime *slimes, BoplRlEntity *entities) {
    BoplRlPlayer *p = &view->players[1-seat];
    /* The stock writer tests alpha again. Zero clocks would mean visible!
     * Use one fixed, fully hidden placeholder, never the true rival clocks. */
    *p = (BoplRlPlayer){.id=p->id, .team=p->team, .flags=4,
        .invisible_time=INT64_C(2)<<32, .ability_time=INT64_C(2)<<32};
    uint32_t ns = 0, ne = 0;
    for (uint32_t i=0; i<view->header.slime_count; i++)
        if (view->slimes[i].owner != p->id) slimes[ns++] = view->slimes[i];
    for (uint32_t i=0; i<view->header.entity_count; i++)
        if (!private_shape(&view->entities[i], p->id)) entities[ne++] = view->entities[i];
    view->slimes = slimes;
    view->entities = entities;
    view->header.slime_count = ns;
    view->header.entity_count = ne;
}

/* Test harness: map 0, 10800 ticks, D0, idle observer with no action history.
 * Return the stock hidden predicate even when running the unfiltered control. */
int witness_row(const BoplRlState *state, int seat, int filter, float *row, unsigned char *mask,
                size_t width, size_t logits) {
    if ((unsigned)seat > 1 || state->header.player_count != 2 ||
        state->players[0].team == state->players[1].team || width != BOPL_OBS_STRIDE ||
        logits != BOPL_LOGITS) return -1;
    BoplRlState view = *state;
    memset(view.telemetry, 0, sizeof(view.telemetry));
    int hidden = bopl_spatial_hidden(state, state->players[1-seat].id, state->players[seat].id);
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
    BoplPuffer env = {0};
    env.players = env.num_agents = env.config.players = 2;
    env.config.max_episode_ticks = 10800;
    env.layout[seat] = 4;
    bopl_set_ablate_of(&env, seat, 112);
    bopl_set_actflags_of(&env, seat, 7);
    env.obs_ptr[seat] = row;
    env.mask_ptr[seat] = mask;
    memset(row, 0, width * sizeof(*row));  /* no critic data */
    bopl4_now_tick = view.header.episode_ticks;
    bopl_encode_v4_row(&env, &view, seat, 0);
    float *prev = row + BOPL4_OBS_PREVIOUS_OFFSET;
    prev[0] = 1;
    for (int h=0; h<BOPL4_HISTORY; h++) prev[BOPL_PREVIOUS_FEATURES+BOPL4_HISTORY_FEATURES*h] = 1;
    bopl4_finish_geo_ext(&env);
    const BoplRlSlime *bodies[BOPL_MAX_PLAYERS];
    bopl_controlling_bodies(&view, bodies);
    bopl_write_mask_bodies(&env, seat, bodies);
    free(slimes); free(entities);
    return hidden;
}
