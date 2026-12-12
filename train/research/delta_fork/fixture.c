/* Test only: replace every world operation on this path with a counter stub.
 * No research_open/reset, plugin, fixture replay or simulator is used. */
#define bopl_rl_fork fixture_fork
#define bopl_rl_close fixture_close
#define bopl_rl_step fixture_step
#define bopl_rl_state fixture_state
#define bopl_rl_events fixture_events
#define bopl_rl_event_support fixture_support
#define bopl_rl_error fixture_error
#include "fork.c"

struct BoplRl { BoplRlState state; BoplRlEvent event; int mode; };
static int allocated;
int fixture_allocated(void) { return allocated; }
const BoplRlState *fixture_state(const BoplRl *w) { return &w->state; }
BoplRl *fixture_fork(const BoplRl *w, BoplRl *reuse) {
    if (reuse || w->mode==1) return NULL;
    BoplRl *dst=malloc(sizeof(*dst));
    if (dst) { *dst=*w; allocated++; }
    return dst;
}
void fixture_close(BoplRl *w) { if (w) { free(w); allocated--; } }
const char *fixture_error(const BoplRl *w) { (void)w; return "expected synthetic failure"; }
int fixture_support(const BoplRl *w) { return w->mode!=2; }
const BoplRlEvent *fixture_events(const BoplRl *w, uint32_t *count) { *count=1; return &w->event; }
int fixture_step(BoplRl *w, const BoplRlAction *a, size_t n, uint32_t repeat) {
    if (n!=2 || repeat!=4 || w->mode==3) return -1;
    BoplRlState *s=&w->state;
    int terminal=a[0].angle==255, timeout=a[0].angle==254;
    uint32_t ticks=terminal?2:4;
    s->header.episode_ticks+=ticks; s->header.tick+=ticks;
    w->event.tick=s->header.episode_ticks;
    for (int p=0;p<2;p++) {
        s->players[p].x=(int64_t)a[p].angle<<32;
        s->telemetry[p].ability_activations[0]+=a[p].buttons;
    }
    if (terminal) {
        s->header.flags|=BOPL_RL_TERMINAL; s->players[0].flags|=2;
        s->players[0].kills++; s->players[1].deaths++;
        s->telemetry[1].deaths_opponent++;
    }
    if (timeout) s->header.flags|=BOPL_RL_TERMINAL|BOPL_RL_TRUNCATED;
    return 0;
}
BoplPuffer *fixture_open(void) {
    ResearchEnv *r=calloc(1, sizeof(*r));
    BoplPuffer *env=&r->env;
    if (bopl_search_shadow_alloc(env, 2)) abort();
    env->players=env->num_agents=2; env->no_autoreset=1; env->repeat=4;
    env->layout[0]=env->layout[1]=4;
    env->reward_kill=0.3f; env->reward_timeout=-0.75f;
    env->config.players=2; env->config.slots=3; env->config.max_episode_ticks=3600;
    env->world=calloc(1, sizeof(*env->world)); allocated++;
    BoplRlState *s=&env->world->state;
    s->header.player_count=2; s->header.flags=BOPL_RL_STARTED;
    for (int i=0;i<2;i++) { s->players[i].id=i+1; s->players[i].team=i; s->players[i].flags=1; }
    research_route(env); bopl_reset_observations(env, s);
    return env;
}
void fixture_mode(BoplPuffer *e, int mode) {
    e->world->mode=mode;
    e->observation_delay=mode==4?9:0;
    ((ResearchEnv*)e)->open=mode==5;
}
/* Include all mutable input buffers and evaluator bookkeeping in the witness. */
static uint64_t mix(uint64_t hash, const void *ptr, size_t n) {
    const unsigned char *b=ptr;
    for (size_t i=0;i<n;i++) hash=(hash^b[i])*1099511628211ULL;
    return hash;
}
uint64_t fixture_hash(ResearchEnv *src) {
    BoplPuffer *e=&src->env;
    uint64_t h=mix(1, src, sizeof(*src));
    h=mix(h, e->world, sizeof(*e->world));
    h=mix(h, e->observations, 2*BOPL_OBS_STRIDE*sizeof(float));
    h=mix(h, e->actions, 2*BOPL_NUM_ATNS*sizeof(float));
    h=mix(h, e->rewards, 2*sizeof(float)); h=mix(h, e->terminals, 2*sizeof(float));
    h=mix(h, e->action_mask, 2*BOPL_LOGITS);
    for (int i=0;i<2;i++) h=mix(h, e->delayed[i].state, sizeof(BoplRlState));
    if (src->style.loaded) h=mix(h, src->style.slots, 2*src->style.program.hist_floats*sizeof(float));
    return mix(h, &bopl4_now_tick, sizeof(bopl4_now_tick));
}
