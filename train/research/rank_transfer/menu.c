/* Single-row R01 D proposals. No policy, environment, recurrent state or world. */
#include "menu.h"
#include "bopl_aim.h"
#include <string.h>

/* Match the evaluator's floating-point mode only for Fourier expansion. */
#ifdef X01_AIM_ONLY
void x01_aim(const float *row, int harmonics, int ar, int b, float *logits) {
    bopl_aim_game_logits(row,harmonics,ar,b,logits);
}
#else
extern void x01_aim(const float *, int, int, int, float *);
#ifdef __FAST_MATH__
#error "Build menu.c separately without fast-math, like the R01 search sampler"
#endif

enum { A=BOPL_ACT_AIM, B=BOPL_ACT_BUTTONS, H=BOPL_ACT_HOLD, BO=9*B, TOP=16 };
_Static_assert(BO+B+H == 165 && A+B+H == 277, "X01 decoder");

/* Identical stream and arithmetic to train/bopl_search.h's K=1 sampler. */
static uint64_t mix(uint64_t *state) {
    uint64_t z=(*state+=0x9E3779B97F4A7C15ull);
    z=(z^(z>>30))*0xBF58476D1CE4E5B9ull;
    z=(z^(z>>27))*0x94D049BB133111EBull;
    return z^(z>>31);
}
static double uniform(uint64_t *state) { return ((double)(mix(state)>>11)+0.5)*0x1p-53; }

/* Inverse-CDF sample and/or log probabilities. Exactly one draw per sampled
 * head, even when the mask forces a singleton. */
static int head(const float *x, const uint8_t *mask, int len, uint64_t *rng, float *lp) {
    float best=-INFINITY;
    int last=-1;
    for (int i=0; i<len; ++i) if (mask[i]) {
        if (x[i]>best) best=x[i];
        last=i;
    }
    if (last<0) return -1;
    double total=0;
    for (int i=0; i<len; ++i) if (mask[i]) total+=exp((double)(x[i]-best));
    if (!isfinite(total) || total<=0) return -1;
    if (lp) {
        float z=(float)log(total);
        for (int i=0; i<len; ++i) lp[i]=mask[i]?x[i]-best-z:-INFINITY;
    }
    if (rng) {
        double u=uniform(rng)*total, acc=0;
        for (int i=0; i<len; ++i) if (mask[i]) {
            acc+=exp((double)(x[i]-best));
            if (u<acc) return i;
        }
    }
    return last;
}

static int valid(const float *row, const uint8_t *mask) {
    if (!row || !mask) return 0;
    for (int i=0; i<165; ++i) if (!isfinite(row[i])) return 0;
    for (int i=0; i<277; ++i) if (mask[i]>1) return 0;
    return 1;
}

int x01_raw(const float row[165], const uint8_t mask[277], uint64_t *rng, int32_t raw[3]) {
    if (!rng || !raw || !valid(row,mask)) return -1;
    uint64_t state=*rng;
    int b=head(row+BO,mask+A,B,&state,NULL);
    if (b<0) return -2;
    float logits[BOPL_LOGITS];
    x01_aim(row,4,1,b,logits);
    int a=head(logits,mask,A,&state,NULL);
    int h=head(row+BO+B,mask+A+B,H,&state,NULL);
    if (a<0 || h<0) return -2;
    raw[0]=a; raw[1]=b; raw[2]=h;
    *rng=state;
    return 0;
}

/* Reproduce R01's NumPy SeedSequence([stream, decision, seat, 104]) →
 * PCG64 → permutation for a compact list of up to three legal single slots.
 * Four 32-bit entropy words exactly; no general-purpose NumPy dependency. */
static uint32_t fold(uint32_t x) { return x^(x>>16); }
static uint32_t scramble(uint32_t v, uint32_t *salt, uint32_t factor) {
    v ^= *salt;
    *salt *= factor;
    return fold(v * *salt);
}
static void shuffle(uint64_t key, int n, int order[3]) {
    if (n<2) return;
    uint32_t s[4]={key>>32, (key>>8)&0xffffff, (key>>6)&1, 104};
    uint32_t salt=0x43b0d7e5u;
    for (int i=0; i<4; ++i) s[i]=scramble(s[i],&salt,0x931e8875u);
    for (int i=0; i<4; ++i) for (int j=0; j<4; ++j) if (i!=j) {
        uint32_t h=scramble(s[i],&salt,0x931e8875u);
        s[j]=fold(0xca01f9ddu*s[j] - 0x4973f715u*h);
    }
    salt=0x8b51f9ddu;
    uint64_t w[4]={0};
    for (int i=0; i<8; ++i) w[i/2] |= (uint64_t)scramble(s[i%4],&salt,0x58f38dedu) << (32*(i%2));
    typedef __uint128_t U;
    const U mul=((U)2549297995355413924ull<<64) | 4865540595714422341ull;
    U inc=((((U)w[2]<<64) | w[3])<<1) | 1;
    U state=((((U)w[0]<<64) | w[1])+inc)*mul+inc;
    uint64_t bits=0;
    int cached=0;
    for (int i=n-1; i>0; --i) {
        int j;
        do {
            if (!cached) {
                state=state*mul+inc;
                uint64_t x=(uint64_t)(state^(state>>64));
                unsigned rot=state>>122;
                bits=(x>>rot)|(x<<((-rot)&63));
            }
            j=bits & (i==2?3:1);
            bits>>=32;
            cached=!cached;
        } while (j>i);
        int tmp=order[i]; order[i]=order[j]; order[j]=tmp;
    }
}

typedef struct { int32_t tuple[3]; float gumbel; } Candidate;

static void append(int32_t out[4][3], int *n, const int32_t tuple[3]) {
    for (int i=0; i<*n; ++i) if (!memcmp(out[i],tuple,sizeof out[i])) return;
    memcpy(out[(*n)++],tuple,sizeof out[0]);
}

int x01_menu(const float row[165], const uint8_t mask[277], const int32_t raw[3],
             uint64_t key, int32_t out[4][3], float logp[4][3]) {
    if (!valid(row,mask) || !raw || !out || !logp || (key&255)>64 || (key&63)) return -1;
    const uint8_t *buttons=mask+A, *holds=mask+A+B;
    if (raw[0]<0 || raw[0]>=A || raw[1]<0 || raw[1]>=B || raw[2]<0 || raw[2]>=H ||
        !mask[raw[0]] || !buttons[raw[1]] || !holds[raw[2]]) return -2;
    int na=0, nb=0, nh=0;
    for (int i=0; i<A; ++i) na+=mask[i];
    for (int i=0; i<B; ++i) nb+=buttons[i];
    for (int i=0; i<H; ++i) nh+=holds[i];
    if (na*nb*nh<TOP) return -3;
    int n=0;
    append(out,&n,raw);
    if (raw[1]>>1 && buttons[0]) {
        if (!holds[0]) return -2; /* R01 idle requires shortest hold */
        append(out,&n,(int32_t[3]){raw[0],0,0});
    }
    uint64_t seed=key+1;
    (void)mix(&seed);
    uint64_t single=mix(&seed), gumbel=mix(&seed);
    int32_t slots[3][3];
    int count=0, order[3]={0,1,2};
    float logits[BOPL_LOGITS], la[B][A], lb[B], lh[H];
    head(row+BO,buttons,B,NULL,lb);
    head(row+BO+B,holds,H,NULL,lh);
    for (int bit=2; bit<=8; bit*=2) {
        if (!buttons[bit] && !buttons[bit+1]) continue;
        uint8_t m[B]={0};
        m[bit]=buttons[bit]; m[bit+1]=buttons[bit+1];
        int b=head(row+BO,m,B,&single,NULL);
        x01_aim(row,4,1,b,logits);
        int a=head(logits,mask,A,&single,NULL);
        int h=head(row+BO+B,holds,H,&single,NULL);
        if (a<0 || h<0) return -2;
        slots[count][0]=a; slots[count][1]=b; slots[count++][2]=h;
    }
    shuffle(key,count,order);
    for (int i=0; i<count && n<4; ++i) append(out,&n,slots[order[i]]);

    /* Only enumerate Gumbels if needed. Its dedicated stream is not observed
     * by any other operation. Preserve R01's float tie order, even at k=16. */
    int fill=n<4, used=0, lowest=0;
    Candidate top[TOP];
    for (int b=0; b<B; ++b) if (buttons[b]) {
        if (!fill && b!=out[0][1] && b!=out[1][1] && b!=out[2][1] && b!=out[3][1]) continue;
        x01_aim(row,4,1,b,logits);
        if (head(logits,mask,A,NULL,la[b])<0) return -2;
        if (!fill) continue;
        for (int h=0; h<H; ++h) if (holds[h]) {
            float lbh=lb[b]+lh[h];
            for (int a=0; a<A; ++a) if (mask[a]) {
                float prior=la[b][a]+lbh;
                float score=prior+(float)(-log(-log(uniform(&gumbel))));
                if (used==TOP && score<=top[lowest].gumbel) continue;
                int at=used<TOP?used++:lowest;
                top[at]=(Candidate){{a,b,h},score};
                if (used==TOP) {
                    lowest=0;
                    for (int i=1; i<TOP; ++i) if (top[i].gumbel<top[lowest].gumbel) lowest=i;
                }
            }
        }
    }
    if (fill && used<TOP) return -3;
    for (int i=0; i<used && n<4; ++i) {
        int best=i;
        for (int j=i+1; j<used; ++j) if (top[j].gumbel>top[best].gumbel) best=j;
        append(out,&n,top[best].tuple);
        top[best]=top[i];
    }
    if (n!=4) return -3;
    for (int i=0; i<4; ++i) {
        int b=out[i][1];
        logp[i][0]=la[b][out[i][0]];
        logp[i][1]=lb[b];
        logp[i][2]=lh[out[i][2]];
        for (int j=0; j<3; ++j) if (!isfinite(logp[i][j])) return -4;
    }
    return 0;
}
#endif
