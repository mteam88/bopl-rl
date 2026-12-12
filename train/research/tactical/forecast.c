/* Simulator-only counterfactual. Never call a policy on a fork. */
#include "bopl_puffer.h"

static int valid(const BoplRlState *s) {
    if (!s || s->header.player_count!=2 || s->header.warmup_ticks!=240 ||
        !(s->header.flags&BOPL_RL_STARTED) || s->header.tick!=240+s->header.episode_ticks ||
        ((s->header.flags&BOPL_RL_TRUNCATED) && !(s->header.flags&BOPL_RL_TERMINAL)) ||
        s->header.flags&BOPL_RL_FAILED || s->header.episode_ticks>10800 ||
        !!(s->header.flags&BOPL_RL_TRUNCATED)!=(s->header.episode_ticks==10800)) return 0;
    for (unsigned i=0;i<s->header.entity_count;i++)
        if (s->entities[i].flags&(3u<<24)) return 0;
    return 1;
}

int valid_live(const BoplPuffer *env) {
    if (!env || env->banks || env->players!=2 || env->team_play || env->repeat!=4 || env->observation_delay ||
        env->config.max_episode_ticks!=10800 || env->config.stocks || env->config.mode || env->config.slots!=3) return 0;
    for (int p=0;p<2;p++)
        if (env->bot_select[p] || bopl_delay_of(env,p) || bopl_actflags_of(env,p) ||
            bopl_layout_of(env,p)!=4 || bopl_ablate_of(env,p)!=112) return 0;
    return valid(bopl_rl_state(env->world));
}

/* `buttons_for` counts decisions including this one. Release after the
 * commitment, maintain aim, predict a neutral rival throughout. */
static int branch(const BoplRl *world, BoplRl **reuse, int me, const int32_t *act,
                  int buttons_for, int chunk, int32_t *out) {
    BoplRl *fork=bopl_rl_fork(world,*reuse);
    if (!fork) return -1;
    *reuse=fork;
    BoplRlAction packet[2]={{0}};
    packet[me].angle=(uint8_t)act[0];
    const unsigned start=bopl_rl_state(world)->header.episode_ticks;
    for (int d=0;d<6;) {
        int end=d<buttons_for && buttons_for<6?buttons_for:6;
        if (end>d+chunk) end=d+chunk;
        packet[me].buttons=d<buttons_for?(uint16_t)act[1]:0;
        if (bopl_rl_step(fork,packet,2,4*(end-d))) return -2;
        const BoplRlState *s=bopl_rl_state(fork);
        if (!valid(s)) return -3;
        int ticks=(int)s->header.episode_ticks-(int)start;
        int flags=s->header.flags, done=!!(flags&BOPL_RL_TERMINAL);
        if (ticks<=4*d || ticks>4*end || (!done && (ticks!=4*end || (flags&BOPL_RL_TRUNCATED)))) return -4;
        if (done || end==6) {
            out[0]=done && !(flags&BOPL_RL_TRUNCATED)?
                !!(s->players[me].flags&2)-!!(s->players[1-me].flags&2):0;
            out[1]=ticks;
            out[2]=flags;
            return 0;
        }
        d=end;
    }
    return -5;
}

int forecast(const BoplPuffer *env, BoplRl **reuse, int me, const int32_t (*acts)[3],
             int n, int chunk, int32_t (*out)[3]) {
    if (!env || !reuse || me<0 || me>1 || !acts || !out || n<1 || n>4 || chunk<1 || chunk>4 ||
        env->players!=2 || env->team_play || env->repeat!=4 || env->observation_delay ||
        env->config.max_episode_ticks!=10800 || env->config.stocks || env->config.mode || env->config.slots!=3 || bopl_actflags_of(env,me)) return -6;
    const BoplRlState *root=bopl_rl_state(env->world);
    if (!valid(root) || root->header.flags&(BOPL_RL_TERMINAL|BOPL_RL_TRUNCATED)) return -7;
    const unsigned tick=root->header.tick;
    const unsigned char *mask=env->mask_ptr[me];
    for (int i=0;i<n;i++) {
        const int32_t *a=acts[i];
        if ((unsigned)a[0]>=256 || (unsigned)a[1]>=16 || (unsigned)a[2]>=5 ||
            !mask[a[0]] || !mask[256+a[1]] || !mask[272+a[2]]) return -8;
        if (env->hold_left[me]>0 && a[1]!=env->held[me]) return -10;
        int hold=env->hold_left[me]>0?env->hold_left[me]:BOPL_HOLD_LENGTHS[a[2]];
        int rc=branch(env->world,reuse,me,a,hold,chunk,out[i]);
        if (rc) return rc;
    }
    return tick==bopl_rl_state(env->world)->header.tick?0:-9;
}

/* Test only: poison the unused other-seat action buffer, restoring afterwards. */
void exchange(BoplPuffer *env, int other, float *a) {
    for (int i=0;i<3;i++) {
        float *p=env->action_ptr[other]+i;
        float prev=*p; *p=a[i]; a[i]=prev;
    }
}
