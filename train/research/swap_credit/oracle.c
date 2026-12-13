/* Exercise the binding, vecenv.h and bopl_puffer.h in one ordinary CPU process.
 * The linker drops unused functions including all simulator and CUDA startup. */
#include "binding.c"

/* The only world is a fixed, empty two-player initial state. c_reset still runs. */
struct BoplRl { BoplRlState initial; };
static BoplRl stub = {.initial={.header={.player_count=2},
                                .players={{.id=1,.team=1},{.id=2,.team=2}}}};
int bopl_rl_reset(BoplRl *w, const BoplRlConfig *cfg) { assert(w==&stub && cfg->players==2); return 0; }
const BoplRlState *bopl_rl_state(const BoplRl *w) { assert(w==&stub); return &w->initial; }
uint32_t bopl_rl_map_count(const BoplRl *w) { return 1; }
uint32_t bopl_rl_ability_count(const BoplRl *w) { return BOPL_ABILITY_COUNT; }
const char *bopl_rl_error(const BoplRl *w) { return "synthetic world"; }
int bopl_rl_reset_pending(const BoplRl *w) { abort(); }
int bopl_rl_reset_begin(BoplRl *w, const BoplRlConfig *cfg) { abort(); }
int bopl_rl_reset_finish(BoplRl *w) { abort(); }
int bopl_rl_event_support(const BoplRl *w) { abort(); }
const BoplRlEvent *bopl_rl_events(const BoplRl *w, uint32_t *count) { abort(); }

enum { N=128 };
static Env envs[N];
static float obs[N][3][OBS_SIZE], rewards[N][3], terminals[N][3];
static StaticVec vec={.envs=envs,.size=N,.gpu_observations=obs}; /* lookup token only */

static void setup(void) {
    bopl_registered[0]=&vec;
    bopl_bank_delay[0]=bopl_bank_delay[1]=1; /* encoded D0 */
    int tags[N];
    for (int i=0;i<N;i++) tags[i]=i%2 ? 1+(i/2)%2 : 0;
    static_vec_set_env_tags(&vec,tags);
    for (int i=0;i<N;i++) {
        Env *e=envs+i;
        e->world=&stub;
        e->config.players=e->players=2; e->config.slots=3;
        e->rng=i+1; e->side_rng=(i*2654435761u)^0x9e3779b9u;
        e->banks=e->tag ? 2 : 0; e->active_bank=e->tag-1;
        e->num_agents=e->banks ? 3 : 2;
        e->repeat=4; e->learner_delay=1; e->reward_timeout=-1;
        for (int j=0;j<e->num_agents;j++) {
            e->obs_ptr[j]=obs[i][j]; e->reward_ptr[j]=rewards[i]+j; e->terminal_ptr[j]=terminals[i]+j;
        }
        c_reset(e);
    }
}

/* Decode the real table with a nonzero fallback. This is routing only:
 * the stub has no observation history buffers. Do not step it with a ring. */
static void routing(void) {
    for (int i=0;i<N;i++) {
        Env *e=envs+i;
        assert(e->observation_delay==0 && e->learner_delay==1 && e->repeat==4);
        e->observation_delay=9;
        assert(!bopl_delay_of(e,0) && !bopl_delay_of(e,1));
        e->learner_delay=0;
        assert(bopl_delay_of(e,e->side)==9 && bopl_delay_of(e,1-e->side)==(e->banks?0:9));
        e->learner_delay=1;
        if (e->banks) {
            int b=e->active_bank;
            assert(b==(i/2)%2 && bopl_bank_delay[b]==1);
            bopl_bank_delay[b]=0;
            assert(!bopl_delay_of(e,e->side) && bopl_delay_of(e,1-e->side)==9);
            bopl_bank_delay[b]=1;
        }
        e->observation_delay=0;
    }
}

static void decision(int i, char kind) {
    assert(i>=0 && i<N);
    Env *e=envs+i;
    BoplRlState state=stub.initial;
    state.header.flags=BOPL_RL_TERMINAL;
    state.header.episode_ticks=4;
    /* W/L relative to learner; in self play, relative to physical seat 0. */
    int aligned=e->boundary_reached;
    switch (kind) {
        case 'N': state.header.flags=0; break; /* no terminal */
        case 'W': state.players[e->side].flags=2; break;
        case 'L': state.players[1-e->side].flags=2; break;
        case 'M': state.players[0].flags=state.players[1].flags=2; break;
        case 'T': state.header.flags|=BOPL_RL_TRUNCATED; break;
        case 'X': break; /* diagnostic: neither winner bit, not truncated */
        default: abort();
    }
    BoplStepPhase phase={0};
    bopl_step_clear(e);
    bopl_step_finish_from(e,&phase,&state);
    assert(!e->failed && e->matches==e->counters.matches+1);
    assert(e->boundary_reached==(kind=='N' ? aligned : 1));
}

int main(void) {
    setup();
    char cmd,kind;
    int i,reset;
    while (scanf(" %c",&cmd)==1) {
        if (cmd=='R') {
            routing();
            puts("ok");
        } else if (cmd=='F') {
            assert(scanf("%d %c",&i,&kind)==2);
            decision(i,kind);
            continue;
        } else if (cmd=='A') {
            assert(scanf("%d%d",&i,&reset)==2);
            printf("%d\n",bopl_vec_count_aligned(obs,i,reset));
        } else if (cmd=='S') {
            for (i=0;i<N;i++) printf("%d",envs[i].side);
            putchar('\n');
        } else if (cmd=='D') {
            Dict d={0};
            static_vec_log(&vec,&d);
            for (int j=0;j<d.size;j++) printf("env/%s=%.17g ",d.items[j].key,d.items[j].value);
            free(d.items);
            double matches=0,episodes=0,wins=0;
            for (i=0;i<N;i++) {
                matches+=envs[i].counters.matches;
                episodes+=envs[i].counters.telemetry[BOPL_EPISODES];
                wins+=envs[i].counters.telemetry[BOPL_WINS];
            }
            printf("matches=%.0f episodes=%.0f wins=%.0f\n",matches,episodes,wins);
        } else abort();
        fflush(stdout);
    }
    return 0;
}
