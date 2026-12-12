/* Offline only. Reuse R01 serial sampler and the private M00 evaluator. */
#include "../rank_next/trace.c"
int x01_last(void *, int, float *, float *, float *);
unsigned long research_overflow(BoplPuffer *);
int research_check(BoplPuffer *);

/* Row: Q, proxy-Q, reward component, terminal, timeout, signed outcome,
 * elapsed ticks, truncation counter delta, then per player (self first)
 * displacement, last decision displacement, deaths, three activation counts.
 * Player anchors can jump when the active body changes. They aren't velocities. */
static double delta(int64_t end, int64_t start) {
    return ((double)end-(double)start)*0x1p-32;
}

int e00(const BoplSearch *live, int me, uint64_t seed, const int32_t (*menu)[3], double out[3][4][24]) {
    if (!live || live->players!=2 || me<0 || me>1 || !live->root_valid || live->limit ||
        live->env->observation_delay || live->env->team_play || !live->aim_ar ||
        live->k!=1 || live->n!=1 || live->depth!=6 || live->rollouts!=4 || live->gamma!=.995f ||
        live->kill!=(float)0.2883693237829292 || live->timeout!=-1.f) return -1;
    BoplSearch s=*live;
    const BoplRlState root=*bopl_rl_state(s.env->world);
    if (s.root_tick!=root.header.tick || root.header.flags&(BOPL_RL_TERMINAL|BOPL_RL_FAILED)) return -2;
    uint64_t shared=bopl_search_mix(&seed)^0xD1B54A32D192ED03ull;
    for (int i=0; i<4; i++) {
        BoplPuffer *sh=s.shadow+i;
        if (bopl_search_shadow_reset(&s,sh)) return -3;
        float *state=s.roll_state, *next=s.roll_next;
        memcpy(state,s.root_state,s.state_floats*sizeof(float));
        uint64_t rng=shared;
        sample(&s,sh,s.root_rows,1-me,&rng);
        const int offsets[]={0,256,272,277};
        for (int j=0;j<3;j++) {
            int a=menu[i][j];
            if (a<0 || a>=offsets[j+1]-offsets[j] || !sh->action_mask[me*BOPL_LOGITS+offsets[j]+a]) return -4;
            sh->actions[3*me+j]=a;
        }
        float ret=0, disc=1;
        int h=0;
        for (int d=1;d<=6;d++) {
            const BoplRlState *st=bopl_rl_state(sh->world);
            BoplRlPlayer prev[2]={st->players[0],st->players[1]};
            int done=bopl_search_shadow_step(sh);
            st=bopl_rl_state(sh->world);
            int ticks=(int)st->header.episode_ticks-(int)root.header.episode_ticks;
            if (research_check(sh) || (st->header.flags&BOPL_RL_FAILED) || ticks<=4*(d-1) ||
                ticks>4*d || (!done && ticks!=4*d)) return -5;
            ret+=disc*sh->rewards[me]; disc*=s.gamma;
            float value=0, proxy=0;
            if (!done) {
                bopl_search_forward_shadow(&s,sh,state,next,me,&value,&rng);
                float *tmp=state; state=next; next=tmp;
                if (d!=1 && d!=3 && d!=6) continue;
                float y[512], belief[48];
                if (x01_last(s.policy,me,y,belief,&proxy)) return -6;
            }
            double *a=out[h][i];
            a[0]=ret+(double)disc*value; a[1]=ret+(double)disc*proxy; a[2]=ret;
            a[3]=done; a[4]=!!(st->header.flags&BOPL_RL_TRUNCATED);
            a[5]=done && !a[4] ? !!(st->players[me].flags&2)-!!(st->players[1-me].flags&2) : 0;
            a[6]=ticks; a[7]=(double)research_overflow(sh)-(double)research_overflow(s.env);
            for (int j=0;j<2;j++) {
                int p=j^me;
                const BoplRlPlayer *now=st->players+p, *old=root.players+p;
                double *b=a+8+8*j;
                b[0]=delta(now->x,old->x); b[1]=delta(now->y,old->y);
                b[2]=delta(now->x,prev[p].x); b[3]=delta(now->y,prev[p].y);
                b[4]=(double)now->deaths-old->deaths;
                for (int k=0;k<3;k++) b[5+k]=(double)st->telemetry[p].ability_activations[k]-root.telemetry[p].ability_activations[k];
            }
            h++;
            if (done) {
                while (h<3) { memcpy(out[h][i],a,24*sizeof(double)); h++; }
                break;
            }
        }
        if (h!=3) return -7;
    }
    return 0;
}
