/* Agent shim; see bopl_agent.h. The decision loop is bopl_puffer.h's own
 * code (bopl_reset_observations, bopl_step_begin_from, bopl_step_sample,
 * bopl_step_finish_from) run on caller-supplied states, the way
 * eval_binding.c's research_step_begin/tick/finish run it on a stepped world.
 * This file only adds: the sidecar reader, the policy forward pass via
 * policy_eval.c, the sampler, and the wire-format decoder. */
#include "bopl_agent.h"
#define BOPL_PUFFER_RECOVER  /* a failed search rollout falls back instead of aborting the game */
#include "bopl_puffer.h"
#include "bopl_search.h"
#include "bopl_aim.h"
#include <errno.h>
#include <stdarg.h>

/* policy_eval.c (no header of its own) */
void *bopl_policy_eval_create_aim(const float *data, size_t count, int batch, int observations, int hidden, int layers,
                                  int use_set, int aim_fourier, int aim_ar);
void *bopl_policy_eval_create_v4(const float *data, size_t count, int batch, int hidden, int layers,
                                 int aim_fourier, int aim_ar, const int *shape);
void *bopl_policy_eval_create_v4_ext(const float *data, size_t count, int batch, int hidden, int layers,
                                     int aim_fourier, int aim_ar, const int *shape, int n_shape, int obs_stride);
int bopl_policy_eval_width(void *handle);
void bopl_policy_eval_step_raw(void *handle, float *observations, const float *state, float *rows, float *next_state);
void bopl_policy_eval_game_logits(void *handle, const float *rows, const int *buttons, float *out);
void bopl_policy_eval_close(void *handle);

#define BOPL_AGENT_ABI 1u
/* The training loadout when a spec carries none (bots): Dash, Bow, Platform,
 * the research_open / binding.c defaults (bopl.ini ability1..3). */
static const int BOPL_AGENT_DEFAULT_ABILITIES[3]={2, 4, 14};
enum { BOPL_AGENT_DEFAULT_WARMUP=240, BOPL_AGENT_DEFAULT_LIMIT=7200, BOPL_AGENT_DEFAULT_DELAY=9, BOPL_AGENT_DEFAULT_REPEAT=4 };

struct BoplAgent {
    BoplPuffer env;          /* first: the decision-loop state */
    BoplStepPhase phase;
    int open, tick, sampled, primed, ended, armed;
    uint32_t expected;
    int players, player;
    /* policy */
    void *policy; int hidden, layers, is_policy, aim_fourier, aim_ar;
    int layout;              /* the policy's observation layout, 3 or BOPL4_LAYOUT_VERSION (bopl_layout_v4.h) */
    int ablate;              /* the checkpoint's v4 writer bits, -1 = process default (v3, scripted) */
    int actflags;            /* the checkpoint's BOPL_ACTFLAG_* bitmask (single_slot_only | no_idle_hold) */
    float *rstate, *rnext, *decoder, *row;  /* decoder: BOPL_LOGITS game logits + value; row: the raw decoder row */
    uint64_t rng;
    int decision[3], decisions;
    /* scripted */
    int kind, level;
    /* configuration */
    int ability[3], warmup, repeat, delay, limit;
    char id[96];
    /* wire decode */
    BoplRlState decoded; BoplRlEntity *entities; BoplRlSlime *slimes; uint32_t ecap, scap;
    /* roster (bopl_agent.h): members opened once, one drawn per round */
    BoplAgent **members; double *weights; char **specs; int count, current;
    char *log_path;
    /* decision-time search (bopl_agent_search): the v4 checkpoint kept for it */
    float *checkpoint; size_t checkpoint_count; int shape[13];
    BoplSearch *search; BoplShadow *shadow;
    int search_live;                 /* searching this round; 0 after a fallback */
    char search_note[320];           /* why this round fell back ("" while searching) */
    long search_stop;                /* episode tick of the fallback, -1 none */
    int hold_saved[BOPL_MAX_PLAYERS][4];   /* hold_run before the decision's latch (the humans' mapping) */
    long n_decisions, n_search, n_raw;     /* this round: policy decisions, chosen by the search, by the raw policy */
    double search_seconds, search_max;
    float *search_times; int search_samples;
    /* Forced decisions (bopl_agent_force): human behaviour cloning. */
    int forced, forced_decision[3], forced_fixed;
};
#define BOPL_SEARCH_SAMPLES 16384
#define BOPL_ROSTER_MAX 64

uint32_t bopl_agent_abi_version(void) { return BOPL_AGENT_ABI; }
int bopl_agent_obs_size(void) { return BOPL_OBS_SIZE; }
int bopl_agent_observation_size(const BoplAgent *a) {
    while (a && a->members) a=a->members[a->current];
    return !a?-1:a->layout==BOPL4_LAYOUT_VERSION?(a->shape[12]?BOPL4_OBS_TOTAL:BOPL4_OBS_SIZE):BOPL_OBS_SIZE;
}
int bopl_agent_logits_size(void) { return BOPL_LOGITS; }

static void bopl_agent_error(char *error, size_t capacity, const char *format, ...) {
    if (!error || !capacity) return;
    va_list args; va_start(args, format);
    vsnprintf(error, capacity, format, args);
    va_end(args);
}

/* ---- SHA-256 (FIPS 180-4), to verify and name the weights ---- */
static const uint32_t bopl_sha_k[64]={
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
#define ROTR(x,n) (((x)>>(n))|((x)<<(32-(n))))
static void bopl_sha_block(uint32_t h[8], const unsigned char *p) {
    uint32_t w[64];
    for (int i=0; i<16; i++) w[i]=(uint32_t)p[4*i]<<24|(uint32_t)p[4*i+1]<<16|(uint32_t)p[4*i+2]<<8|p[4*i+3];
    for (int i=16; i<64; i++) {
        uint32_t s0=ROTR(w[i-15],7)^ROTR(w[i-15],18)^(w[i-15]>>3), s1=ROTR(w[i-2],17)^ROTR(w[i-2],19)^(w[i-2]>>10);
        w[i]=w[i-16]+s0+w[i-7]+s1;
    }
    uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],f=h[5],g=h[6],hh=h[7];
    for (int i=0; i<64; i++) {
        uint32_t t1=hh+(ROTR(e,6)^ROTR(e,11)^ROTR(e,25))+((e&f)^(~e&g))+bopl_sha_k[i]+w[i];
        uint32_t t2=(ROTR(a,2)^ROTR(a,13)^ROTR(a,22))+((a&b)^(a&c)^(b&c));
        hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
}
static void bopl_sha256_hex(const unsigned char *data, size_t length, char out[65]) {
    uint32_t h[8]={0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    size_t i=0;
    for (; i+64<=length; i+=64) bopl_sha_block(h, data+i);
    unsigned char tail[128]; size_t rest=length-i; memcpy(tail, data+i, rest); tail[rest++]=0x80;
    size_t padded=rest<=56?64:128; memset(tail+rest, 0, padded-rest);
    uint64_t bits=(uint64_t)length*8;
    for (int b=0; b<8; b++) tail[padded-1-b]=(unsigned char)(bits>>(8*b));
    for (size_t j=0; j<padded; j+=64) bopl_sha_block(h, tail+j);
    for (int j=0; j<8; j++) snprintf(out+8*j, 9, "%08x", h[j]);
}

/* ---- sidecar reader: the few keys the loop depends on ----
 * A key is located as the quoted name followed by ':' (so "episode_ticks"
 * does not match inside "max_episode_ticks"); the first occurrence wins,
 * which is the top-level one for the keys that also appear nested. */
static const char *bopl_json_find(const char *json, const char *key) {
    size_t n=strlen(key);
    for (const char *p=json; (p=strstr(p, key)); p+=n) {
        if (p==json || p[-1]!='"' || p[n]!='"') continue;
        const char *q=p+n+1; while (*q==' '||*q=='\t'||*q=='\n'||*q=='\r') q++;
        if (*q!=':') continue;
        q++; while (*q==' '||*q=='\t'||*q=='\n'||*q=='\r') q++;
        return q;
    }
    return NULL;
}
static int bopl_json_int(const char *json, const char *key, long *out) {
    const char *v=bopl_json_find(json, key); if (!v) return 0;
    char *end; errno=0; long value=strtol(v, &end, 10);
    if (end==v || errno) return 0;
    if (*end=='.') { /* 7200.0 */ strtod(v, &end); }
    *out=value; return 1;
}
static int bopl_json_string(const char *json, const char *key, char *out, size_t capacity) {
    const char *v=bopl_json_find(json, key); if (!v || *v!='"') return 0;
    v++; const char *end=strchr(v, '"'); if (!end || (size_t)(end-v)>=capacity) return 0;
    memcpy(out, v, (size_t)(end-v)); out[end-v]=0; return 1;
}
static int bopl_json_ints(const char *json, const char *key, long *out, int count) {
    const char *v=bopl_json_find(json, key); if (!v || *v!='[') return 0;
    v++;
    for (int i=0; i<count; i++) {
        char *end; out[i]=strtol(v, &end, 10); if (end==v) return 0;
        v=end; while (*v==' '||*v==',') v++;
    }
    return 1;
}
static unsigned char *bopl_read_file(const char *path, size_t *length) {
    FILE *f=fopen(path, "rb"); if (!f) return NULL;
    if (fseek(f, 0, SEEK_END)) { fclose(f); return NULL; }
    long size=ftell(f); if (size<0) { fclose(f); return NULL; }
    rewind(f);
    unsigned char *data=malloc((size_t)size+1); if (!data) { fclose(f); return NULL; }
    if (fread(data, 1, (size_t)size, f)!=(size_t)size) { free(data); fclose(f); return NULL; }
    fclose(f); data[size]=0; *length=(size_t)size; return data;
}

/* ---- construction ---- */
static int bopl_agent_env_alloc(BoplAgent *a) {
    BoplPuffer *env=&a->env;
    int n=a->players;
    env->players=n; env->num_agents=n; env->repeat=a->repeat; env->observation_delay=a->delay;
    env->no_autoreset=1;
    env->reward_kill=0.1f; env->reward_timeout=0; env->reward_self_death=0;
    bopl_rl_default_config(&env->config, (uint32_t)n);
    env->config.stocks=0; env->config.max_episode_ticks=(uint32_t)a->limit; env->config.warmup_ticks=(uint32_t)a->warmup;
    for (int i=0; i<n; i++) for (int s=0; s<3; s++) env->config.player[i].abilities[s]=(uint32_t)a->ability[s];
    /* Row memory is BOPL_OBS_STRIDE (the larger layout); the policy's player is
     * encoded in its checkpoint's layout, every other row stays v3 (unread). */
    env->layout[a->player]=a->layout;
    bopl_set_ablate_of(env, a->player, a->ablate);
    bopl_set_actflags_of(env, a->player, a->actflags);
    env->observations=calloc((size_t)n*BOPL_OBS_STRIDE, sizeof(float));
    env->actions=calloc((size_t)n*BOPL_NUM_ATNS, sizeof(float));
    env->rewards=calloc((size_t)n, sizeof(float)); env->terminals=calloc((size_t)n, sizeof(float));
    env->action_mask=calloc((size_t)n*BOPL_LOGITS, 1);
    if (!env->observations || !env->actions || !env->rewards || !env->terminals || !env->action_mask) return -1;
    for (int s=0; s<n; s++) {
        env->obs_ptr[s]=env->observations+(size_t)s*BOPL_OBS_STRIDE; env->action_ptr[s]=env->actions+BOPL_NUM_ATNS*s;
        env->reward_ptr[s]=env->rewards+s; env->terminal_ptr[s]=env->terminals+s;
        env->mask_ptr[s]=env->action_mask+(size_t)s*BOPL_LOGITS;
    }
    return 0;
}

static int bopl_agent_open_policy(BoplAgent *a, const char *path, char *error, size_t capacity) {
    size_t length=0, json_length=0;
    unsigned char *data=bopl_read_file(path, &length);
    if (!data) { bopl_agent_error(error, capacity, "cannot read checkpoint %s", path); return -1; }
    char sidecar[4096]; snprintf(sidecar, sizeof(sidecar), "%s.json", path);
    unsigned char *json=bopl_read_file(sidecar, &json_length);
    if (!json) { free(data); bopl_agent_error(error, capacity, "cannot read sidecar %s", sidecar); return -1; }
    const char *j=(const char*)json;
    char architecture[64]="", sha[80]="", precision[32]="";
    long obs=0, hidden=0, layers=0, sizes[3]={0,0,0}, value=0;
    int ok=bopl_json_string(j, "architecture", architecture, sizeof(architecture))
        && bopl_json_int(j, "obs_size", &obs) && bopl_json_int(j, "hidden", &hidden)
        && bopl_json_int(j, "num_layers", &layers) && bopl_json_ints(j, "action_sizes", sizes, 3)
        && bopl_json_string(j, "weights_sha256", sha, sizeof(sha));
    if (!ok) { free(data); free(json); bopl_agent_error(error, capacity, "sidecar %s lacks architecture/obs_size/hidden/num_layers/action_sizes/weights_sha256", sidecar); return -1; }
    if (bopl_json_string(j, "precision", precision, sizeof(precision)) && strcmp(precision, "float32")) {
        free(data); free(json); bopl_agent_error(error, capacity, "sidecar precision %s (float32 expected)", precision); return -1;
    }
    int set=!strcmp(architecture, BOPL_ARCHITECTURE), linear=!strcmp(architecture, "puffernet-mingru"),
        v4=!strcmp(architecture, BOPL4_ARCHITECTURE);
    if (!set && !linear && !v4) { free(data); free(json); bopl_agent_error(error, capacity, "unknown architecture %s", architecture); return -1; }
    /* Policy v4 / Native v5 encoder shape (bopl_v4_eval.h): 8 required v4 keys + 5 optional v5 keys. */
    static const char *shape_keys[8]={"set_dim", "set_inner", "flat_dim", "ffn_dim", "critic_dim", "critic_privileged", "critic_detach", "mean_pool"};
    static const char *v5_keys[5]={"ent_attn", "pre_ffn_dim", "critic_bins", "belief_aux", "geo_ext"};
    int shape[13]={0};
    if (v4) {
        for (int k=0; k<8; k++) {
            if (!bopl_json_int(j, shape_keys[k], &value)) { free(data); free(json); bopl_agent_error(error, capacity, "sidecar %s lacks v4_shape.%s", sidecar, shape_keys[k]); return -1; }
            shape[k]=(int)value;
        }
        for (int k=0; k<5; k++)
            if (bopl_json_int(j, v5_keys[k], &value)) shape[8+k]=(int)value;
    }
    a->layout=v4?BOPL4_LAYOUT_VERSION:3;
    long obs_expected=v4?(shape[12]?BOPL4_OBS_TOTAL:BOPL4_OBS_SIZE):BOPL_OBS_SIZE;
    if (obs!=obs_expected || sizes[0]!=BOPL_ACT_AIM || sizes[1]!=BOPL_ACT_BUTTONS || sizes[2]!=BOPL_ACT_HOLD) {
        free(data); free(json);
        bopl_agent_error(error, capacity, "checkpoint layout obs %ld heads %ld/%ld/%ld; this library is obs %ld heads %d/%d/%d for %s",
                         obs, sizes[0], sizes[1], sizes[2], obs_expected, BOPL_ACT_AIM, BOPL_ACT_BUTTONS, BOPL_ACT_HOLD, architecture);
        return -1;
    }
    /* The writer bits the checkpoint trained under (v4_shape.ablate: the
     * ablations and layout v4.1's aim rays), applied to this agent's row only
     * (bopl_agent_env_alloc), so agents of different families share a process. */
    a->ablate=v4?(bopl_json_int(j, "ablate", &value)?(int)value:0):-1;
    char actual[65]; bopl_sha256_hex(data, length, actual);
    if (strcmp(actual, sha)) { free(data); free(json); bopl_agent_error(error, capacity, "weights sha256 %s does not match sidecar %s", actual, sha); return -1; }
    if (length%sizeof(float)) { free(data); free(json); bopl_agent_error(error, capacity, "checkpoint size %zu is not float32", length); return -1; }
    /* The training configuration the checkpoint carries. */
    if (bopl_json_int(j, "observation_delay_ticks", &value)) a->delay=(int)value;
    /* A zero-delay learner may have trained with a nine-tick ring for frozen opponents. */
    if (bopl_json_int(j, "learner_delay_ticks", &value) && value==0) a->delay=0;
    if (bopl_json_int(j, "action_repeat", &value)) a->repeat=(int)value;
    if (bopl_json_int(j, "warmup_ticks", &value)) a->warmup=(int)value;
    if (bopl_json_int(j, "max_episode_ticks", &value)) a->limit=(int)value;
    else if (bopl_json_int(j, "episode_ticks", &value)) a->limit=(int)value;
    const char *slots[3]={"ability1", "ability2", "ability3"};
    for (int s=0; s<3; s++) if (bopl_json_int(j, slots[s], &value)) a->ability[s]=(int)value;
    /* Aim head parameterisation (bopl_aim.h); absent in checkpoints from before 2026-09-12 = plain. */
    if (bopl_json_int(j, "aim_fourier", &value)) a->aim_fourier=(int)value;
    if (bopl_json_int(j, "aim_ar", &value)) a->aim_ar=(int)value;
    a->actflags=0;
    if (bopl_json_int(j, "single_slot_only", &value) && value) a->actflags|=BOPL_ACTFLAG_SINGLE_SLOT;
    if (bopl_json_int(j, "no_idle_hold", &value) && value) a->actflags|=BOPL_ACTFLAG_NO_IDLE_HOLD;
    free(json);
    if (a->aim_fourier<0 || a->aim_fourier>BOPL_AIM_MAX_HARMONICS || a->aim_ar<0 || a->aim_ar>1) {
        free(data); bopl_agent_error(error, capacity, "unsupported aim_fourier %d / aim_ar %d", a->aim_fourier, a->aim_ar); return -1;
    }
    if (a->delay!=0 && (a->delay!=9 || a->repeat!=4)) { free(data); bopl_agent_error(error, capacity, "unsupported observation delay %d / repeat %d", a->delay, a->repeat); return -1; }
    a->policy=v4?bopl_policy_eval_create_v4_ext((const float*)data, length/sizeof(float), 1, (int)hidden, (int)layers, a->aim_fourier, a->aim_ar, shape, 13, BOPL_OBS_STRIDE)
                :bopl_policy_eval_create_aim((const float*)data, length/sizeof(float), 1, BOPL_OBS_SIZE, (int)hidden, (int)layers, set, a->aim_fourier, a->aim_ar);
    /* A v4 checkpoint stays loaded for bopl_agent_search (its own batch-N evaluator). */
    if (v4 && a->policy) { a->checkpoint=(float*)data; a->checkpoint_count=length/sizeof(float); memcpy(a->shape, shape, sizeof(a->shape)); }
    else free(data);
    if (!a->policy) { bopl_agent_error(error, capacity, "weights (%zu floats) do not fit %s hidden %ld layers %ld aim_fourier %d aim_ar %d", length/sizeof(float), architecture, hidden, layers, a->aim_fourier, a->aim_ar); return -1; }
    a->hidden=(int)hidden; a->layers=(int)layers; a->is_policy=1;
    a->rstate=calloc((size_t)layers*hidden, sizeof(float)); a->rnext=calloc((size_t)layers*hidden, sizeof(float));
    a->decoder=calloc(BOPL_DECODER, sizeof(float));
    a->row=calloc((size_t)bopl_policy_eval_width(a->policy)+1, sizeof(float));
    if (!a->rstate || !a->rnext || !a->decoder || !a->row) { bopl_agent_error(error, capacity, "out of memory"); return -1; }
    snprintf(a->id, sizeof(a->id), "policy:%s", sha);
    return 0;
}

static int bopl_agent_open_bot(BoplAgent *a, const char *spec, char *error, size_t capacity) {
    static const char *levels[BOPL_BOT_LEVELS]={"easy", "medium", "hard"};
    for (int kind=1; kind<=BOPL_BOT_KINDS; kind++) for (int level=0; level<BOPL_BOT_LEVELS; level++) {
        char name[64]; snprintf(name, sizeof(name), "%s-%s", BOPL_BOT_NAMES[kind], levels[level]);
        if (strcmp(name, spec)) continue;
        if (kind==BOPL_BOT_SEARCH) {
            bopl_agent_error(error, capacity, "the search bot plans by forking the in-process simulator every decision; it cannot follow a game it does not step. Pick a checkpoint or one of the scripted kinds (archer|pursuer|evasive|mixed[-v2]|rusher-easy|medium|hard).");
            return -1;
        }
        a->kind=kind; a->level=level; a->layout=3; a->ablate=-1;
        snprintf(a->id, sizeof(a->id), "bot:%s", name);
        return 0;
    }
    bopl_agent_error(error, capacity, "unknown agent '%s': give a policy-*.bin checkpoint (with its .bin.json sidecar) or a scripted bot <archer|pursuer|evasive|mixed>[-v2]-<easy|medium|hard> or rusher-<easy|medium|hard>", spec);
    return -1;
}

/* Roster file (spec "<...>.roster"): one member per line, "<spec>[<ws><weight>]",
 * '#' comments and blank lines ignored; specs are checkpoints or bots (no
 * nested rosters), relative paths resolve against the roster's directory.
 * Every member is opened up front; bopl_agent_reset draws one for the round
 * (weighted, from the round seed, so a session is reproducible) and appends
 * {"seed","member","spec","id"} to $BOPL_AGENT_ROSTER_LOG or "<roster>.log"
 * for Tools/play_vs_agent_results.py to attribute rounds. The game reads the
 * loadout, warmup and episode length once per match, so members must agree. */
static int bopl_agent_open_roster(BoplAgent *a, const char *path, char *error, size_t capacity) {
    size_t length=0;
    unsigned char *text=bopl_read_file(path, &length);
    if (!text) { bopl_agent_error(error, capacity, "cannot read roster %s", path); return -1; }
    a->members=calloc(BOPL_ROSTER_MAX, sizeof(*a->members)); a->weights=calloc(BOPL_ROSTER_MAX, sizeof(*a->weights));
    a->specs=calloc(BOPL_ROSTER_MAX, sizeof(*a->specs));
    if (!a->members || !a->weights || !a->specs) { free(text); bopl_agent_error(error, capacity, "out of memory"); return -1; }
    char dir[4096]; snprintf(dir, sizeof(dir), "%s", path);
    char *slash=strrchr(dir, '/'); if (slash) slash[1]=0; else dir[0]=0;
    char *line=(char*)text, *next;
    int number=0;
    for (; line; line=next, number++) {
        next=strchr(line, '\n'); if (next) *next++=0;
        char *hash=strchr(line, '#'); if (hash) *hash=0;
        while (*line==' '||*line=='\t'||*line=='\r') line++;
        size_t n=strlen(line); while (n && (line[n-1]==' '||line[n-1]=='\t'||line[n-1]=='\r')) line[--n]=0;
        if (!n) continue;
        if (a->count>=BOPL_ROSTER_MAX) { free(text); bopl_agent_error(error, capacity, "roster %s: more than %d members", path, BOPL_ROSTER_MAX); return -1; }
        char *space=line; while (*space && *space!=' ' && *space!='\t') space++;
        double weight=1;
        if (*space) { *space++=0; while (*space==' '||*space=='\t') space++; char *end; weight=strtod(space, &end); if (end==space || weight<=0) { bopl_agent_error(error, capacity, "roster %s line %d: bad weight '%s'", path, number+1, space); free(text); return -1; } }
        size_t sl=strlen(line);
        if (sl>7 && !strcmp(line+sl-7, ".roster")) { free(text); bopl_agent_error(error, capacity, "roster %s line %d: nested roster", path, number+1); return -1; }
        char resolved[4096];
        if (sl>4 && !strcmp(line+sl-4, ".bin") && line[0]!='/') snprintf(resolved, sizeof(resolved), "%s%s", dir, line); else snprintf(resolved, sizeof(resolved), "%s", line);
        char member_error[512];
        BoplAgent *m=bopl_agent_open(resolved, a->players, a->player, member_error, sizeof(member_error));
        if (!m) { bopl_agent_error(error, capacity, "roster %s line %d (%s): %s", path, number+1, line, member_error); free(text); return -1; }
        if (a->count) {
            BoplAgent *f=a->members[0];
            if (memcmp(f->ability, m->ability, sizeof(f->ability)) || f->warmup!=m->warmup || f->limit!=m->limit) {
                bopl_agent_error(error, capacity, "roster %s line %d (%s): loadout %d,%d,%d warmup %d limit %d differs from the first member's %d,%d,%d / %d / %d",
                                 path, number+1, line, m->ability[0], m->ability[1], m->ability[2], m->warmup, m->limit,
                                 f->ability[0], f->ability[1], f->ability[2], f->warmup, f->limit);
                bopl_agent_close(m); free(text); return -1;
            }
        } else { memcpy(a->ability, m->ability, sizeof(a->ability)); a->warmup=m->warmup; a->limit=m->limit; a->delay=m->delay; a->repeat=m->repeat; }
        a->members[a->count]=m; a->weights[a->count]=weight; a->specs[a->count]=strdup(resolved); a->count++;
    }
    free(text);
    if (!a->count) { bopl_agent_error(error, capacity, "roster %s has no members", path); return -1; }
    const char *log=getenv("BOPL_AGENT_ROSTER_LOG");
    char fallback[4096]; if (!log || !*log) { snprintf(fallback, sizeof(fallback), "%s.log", path); log=fallback; }
    a->log_path=strdup(log);
    const char *base=strrchr(path, '/'); base=base?base+1:path;
    snprintf(a->id, sizeof(a->id), "roster:%.*s", (int)(strlen(base)-7), base);
    return 0;
}

static uint64_t bopl_splitmix(uint64_t *state);
static void bopl_roster_reset(BoplAgent *a, uint32_t seed) {
    uint64_t rng=(uint64_t)seed*0x9E3779B97F4A7C15ull+0x632BE59BD9B4E019ull;
    double total=0; for (int i=0; i<a->count; i++) total+=a->weights[i];
    double u=(double)(bopl_splitmix(&rng)>>11)*(1.0/9007199254740992.0)*total, acc=0;
    int pick=a->count-1;
    for (int i=0; i<a->count; i++) { acc+=a->weights[i]; if (u<acc) { pick=i; break; } }
    a->current=pick;
    bopl_agent_reset(a->members[pick], seed);
    FILE *f=a->log_path?fopen(a->log_path, "a"):NULL;
    if (f) { fprintf(f, "{\"seed\": %u, \"member\": %d, \"spec\": \"%s\", \"id\": \"%s\"}\n", seed, pick, a->specs[pick], a->members[pick]->id); fclose(f); }
}

BoplAgent *bopl_agent_open(const char *spec, int players, int player, char *error, size_t capacity) {
    if (error && capacity) error[0]=0;
    if (!spec || !*spec) { bopl_agent_error(error, capacity, "empty agent spec"); return NULL; }
    if (players<1 || players>BOPL_MAX_PLAYERS || player<0 || player>=players) { bopl_agent_error(error, capacity, "players %d / player %d", players, player); return NULL; }
    size_t n=strlen(spec);
    if (n>7 && !strcmp(spec+n-7, ".roster")) {
        BoplAgent *a=calloc(1, sizeof(*a));
        if (!a) { bopl_agent_error(error, capacity, "out of memory"); return NULL; }
        a->players=players; a->player=player;
        if (bopl_agent_open_roster(a, spec, error, capacity)) { bopl_agent_close(a); return NULL; }
        return a;
    }
    BoplAgent *a=calloc(1, sizeof(*a));
    if (!a) { bopl_agent_error(error, capacity, "out of memory"); return NULL; }
    a->players=players; a->player=player;
    memcpy(a->ability, BOPL_AGENT_DEFAULT_ABILITIES, sizeof(a->ability));
    a->warmup=BOPL_AGENT_DEFAULT_WARMUP; a->limit=BOPL_AGENT_DEFAULT_LIMIT; a->delay=BOPL_AGENT_DEFAULT_DELAY; a->repeat=BOPL_AGENT_DEFAULT_REPEAT;
    int status=n>4 && !strcmp(spec+n-4, ".bin")?bopl_agent_open_policy(a, spec, error, capacity):bopl_agent_open_bot(a, spec, error, capacity);
    if (status || bopl_agent_env_alloc(a)) { if (!status) bopl_agent_error(error, capacity, "out of memory"); bopl_agent_close(a); return NULL; }
    if (a->kind) { a->env.bot_select[player]=(uint8_t)a->kind; a->env.bot_select_level[player]=(uint8_t)a->level; }
    return a;
}

void bopl_agent_close(BoplAgent *a) {
    if (!a) return;
    if (a->members) {
        for (int i=0; i<a->count; i++) { bopl_agent_close(a->members[i]); free(a->specs[i]); }
        free(a->members); free(a->weights); free(a->specs); free(a->log_path);
        free(a); return;
    }
    bopl_policy_eval_close(a->policy);
    bopl_search_close(a->search);
    free(a->checkpoint); free(a->search_times);
    free(a->rstate); free(a->rnext); free(a->decoder); free(a->row);
    BoplPuffer *env=&a->env;
    free(env->observations); free(env->actions); free(env->rewards); free(env->terminals); free(env->action_mask);
    for (int i=0; i<2; i++) bopl_state_copy_free(&env->delayed[i]);
    bopl_state_copy_free(&env->sample_copy);
    free(a->entities); free(a->slimes);
    free(a);
}

void bopl_agent_reset(BoplAgent *a, uint32_t seed) {
    if (!a) return;
    if (a->members) { bopl_roster_reset(a, seed); return; }
    BoplPuffer *env=&a->env;
    env->config.seed=seed; env->rng=seed;
    env->bot_rng=env->config.seed*2654435761u^0x9E3779B9u;
    if (a->kind) bopl_bot_reset(&env->bots[a->player], a->kind, a->level, bopl_bot_seed(env, a->player));
    /* splitmix64 stream for the sampler, seeded per round like evaluate.py's
     * torch.Generator().manual_seed(seed*7+side). */
    a->rng=(uint64_t)seed*7u+(uint64_t)a->player;
    if (a->rstate) memset(a->rstate, 0, (size_t)a->layers*a->hidden*sizeof(float));
    a->open=0; a->tick=0; a->sampled=0; a->primed=0; a->ended=0; a->armed=1; a->expected=0; a->decisions=0;
    memset(a->decision, 0, sizeof(a->decision));
    memset(&a->phase, 0, sizeof(a->phase));
    memset(env->actions, 0, (size_t)a->players*BOPL_NUM_ATNS*sizeof(float));
    if (a->search) {
        /* The search's own streams (rollouts, candidates) per round, apart from the sampler's. */
        uint64_t mix=(uint64_t)seed*0x9E3779B97F4A7C15ull^(0x5EA4C4u+(uint64_t)a->player);
        uint64_t stream=bopl_splitmix(&mix);
        bopl_search_reset(a->search, stream?stream:1);
        a->search_live=1; a->search_note[0]=0; a->search_stop=-1;
        a->n_decisions=a->n_search=a->n_raw=0; a->search_seconds=a->search_max=0; a->search_samples=0;
    }
}

static uint64_t bopl_splitmix(uint64_t *state) {
    uint64_t z=(*state+=0x9E3779B97F4A7C15ull);
    z=(z^(z>>30))*0xBF58476D1CE4E5B9ull; z=(z^(z>>27))*0x94D049BB133111EBull;
    return z^(z>>31);
}
/* One categorical draw from softmax(logits) over the allowed indices, the
 * distribution torch.multinomial samples from in evaluate.py (masked entries
 * -> -inf). Inverse-CDF on a uniform in [0,1). */
static int bopl_sample_head(const float *logits, const unsigned char *mask, int count, uint64_t *rng) {
    float best=-INFINITY; int allowed=0, last=-1;
    for (int i=0; i<count; i++) if (mask[i]) { allowed++; last=i; if (logits[i]>best) best=logits[i]; }
    if (!allowed) return 0;
    double total=0;
    for (int i=0; i<count; i++) if (mask[i]) total+=exp((double)(logits[i]-best));
    double u=(double)(bopl_splitmix(rng)>>11)*(1.0/9007199254740992.0)*total, acc=0;
    for (int i=0; i<count; i++) if (mask[i]) { acc+=exp((double)(logits[i]-best)); if (u<acc) return i; }
    return last;
}

/* The action mask of the shim's player from the game's state. bopl_write_mask
 * (bopl_puffer.h) reads the bow slot of the controlling slime from
 * bopl_rl_state(env->world); the shim has no world (the game is the world), so
 * that rule silently never applied here: re-pressing the bow while it is held
 * (hold_run) was allowed, unlike training and the evaluator. Same rules, the
 * state passed in. */
static void bopl_agent_write_mask(BoplAgent *a, const BoplRlState *state) {
    BoplPuffer *env=&a->env;
    int player=a->player;
    unsigned char *mask=env->mask_ptr[player];
    memset(mask, 1, BOPL_LOGITS);
    if (env->hold_left[player]>0) {
        memset(mask+BOPL_ACT_AIM, 0, BOPL_ACT_BUTTONS+BOPL_ACT_HOLD);
        mask[BOPL_ACT_AIM+env->held[player]]=1;
        mask[BOPL_ACT_AIM+BOPL_ACT_BUTTONS]=1;
        return;
    }
    if (bopl_actflags_of(env, player)&BOPL_ACTFLAG_SINGLE_SLOT)
        for (int b=0; b<BOPL_ACT_BUTTONS; b++) {
            int ab=b&14;
            if (ab&(ab-1)) mask[BOPL_ACT_AIM+b]=0;
        }
    if (!state || player>=(int)state->header.player_count) return;
    const BoplRlPlayer *self=&state->players[player];
    const BoplRlSlime *controller=bopl_controlling_slime(state, self->id, bopl_fix(self->x), bopl_fix(self->y));
    if (!controller) return;
    for (int slot=0; slot<3; slot++) {
        if (!((controller->ability_flags[slot]&1) && controller->abilities[slot]==4)) continue;
        int bow=slot+1;
        if (env->hold_run[player][bow]>0)
            for (int b=0; b<BOPL_ACT_BUTTONS; b++) if (b&(1<<bow)) mask[BOPL_ACT_AIM+b]=0;
        return;
    }
}

/* ---- decision-time search (bopl_agent_search) ---- */
static void bopl_agent_search_stop(BoplAgent *a, uint32_t tick, const char *format, ...) {
    if (!a->search_live) return;
    a->search_live=0; a->search_stop=(long)tick;
    va_list args; va_start(args, format);
    vsnprintf(a->search_note, sizeof(a->search_note), format, args);
    va_end(args);
    fprintf(stderr, "BOPL_AGENT_SEARCH: raw policy for the rest of the round from episode tick %u: %s\n", tick, a->search_note);
}
/* The agent's decision at episode tick e by the search, from a fork of the
 * shadow world, which is the game's S_e when it is tracking (RlAgent checks
 * S_e against it before this tick). The raw decision already in a->decision
 * stands when the search cannot run; any failure ends the search for the
 * round. */
static void bopl_agent_search_decide(BoplAgent *a, const BoplRlState *before) {
    if (!a->search_live) { a->n_raw++; a->n_decisions++; return; }
    double t0=bopl_search_now();
    BoplPuffer *env=&a->env;
    uint32_t e=before->header.episode_ticks;
    a->n_decisions++;
    BoplRl *world=bopl_shadow_world(a->shadow);
    const BoplRlState *now=world?bopl_rl_state(world):NULL;
    if (!now) {
        int status=bopl_shadow_status(a->shadow);
        bopl_agent_search_stop(a, e, "shadow %s%s%s", bopl_shadow_status_name(status), status==BOPL_SHADOW_OFF?"":": ", status==BOPL_SHADOW_OFF?"":bopl_shadow_report(a->shadow));
        a->n_raw++; return;
    }
    if (bopl_shadow_episode_tick(a->shadow)!=e || now->header.episode_ticks!=e || now->header.player_count!=(uint32_t)a->players) {
        bopl_agent_search_stop(a, e, "shadow at episode tick %u (%u steps, %u players) for the decision at %u",
                               now->header.episode_ticks, bopl_shadow_episode_tick(a->shadow), now->header.player_count, e);
        a->n_raw++; return;
    }
    if ((int)e>=a->limit) { bopl_agent_search_stop(a, e, "episode cap %d reached", a->limit); a->n_raw++; return; }
    /* The search forks the shadow, whose kill/death counters start at zero
     * every round and whose telemetry counts (the game's record carries
     * match totals and no telemetry): the reward baselines the rollouts
     * difference against come from the shadow's own S_e for the search. */
    uint32_t kills[BOPL_MAX_PLAYERS], deaths[BOPL_MAX_PLAYERS];
    BoplRlTelemetry telemetry[BOPL_MAX_PLAYERS];
    memcpy(kills, env->kills, sizeof(kills)); memcpy(deaths, env->deaths, sizeof(deaths));
    memcpy(telemetry, env->previous_telemetry, sizeof(telemetry));
    for (int i=0; i<a->players; i++) { env->kills[i]=(uint32_t)bopl_opponent_kills(now, i); env->deaths[i]=now->players[i].deaths; }
    memcpy(env->previous_telemetry, now->telemetry, sizeof(telemetry));
    env->world=world;
    int out[3]={0, 0, 0}, searched=0;
    volatile int status=0;
    jmp_buf recover;
    bopl_recover_point=&recover;
    if (setjmp(recover)) status=-2;
    else status=bopl_search_act_at(a->search, a->player, e, out, &searched);
    bopl_recover_point=NULL;
    env->world=NULL;
    memcpy(env->kills, kills, sizeof(kills)); memcpy(env->deaths, deaths, sizeof(deaths));
    memcpy(env->previous_telemetry, telemetry, sizeof(telemetry));
    if (status) {
        bopl_agent_search_stop(a, e, "%s", status==-2?"a rollout failed (the sim's error is on stderr: \"Bopl RL stopped\")":a->search->error);
        a->n_raw++; return;
    }
    memcpy(a->decision, out, sizeof(out));
    a->n_search++;
    double seconds=bopl_search_now()-t0;
    a->search_seconds+=seconds; if (seconds>a->search_max) a->search_max=seconds;
    if (a->search_times && a->search_samples<BOPL_SEARCH_SAMPLES) a->search_times[a->search_samples++]=(float)seconds;
}
/* The other players' part of the decision that just ended, from the packets
 * the shadow was stepped with: they are humans, not this shim's players, so
 * their routed actions were zero. Their last tick's input becomes the
 * decision's action (aim, the four action buttons) with the shortest hold, the
 * one latch semantics a per-tick input has, so their own-action tails, the
 * critic's opponent block and their masks are what the search's opponent
 * model (the same checkpoint) expects. Only with the search on: the raw policy
 * reads its own row alone. */
static void bopl_agent_map_humans(BoplAgent *a, uint32_t e) {
    if (!a->search_live || bopl_shadow_status(a->shadow)!=BOPL_SHADOW_TRACKING || bopl_shadow_episode_tick(a->shadow)!=e) return;
    BoplRlAction packets[BOPL_MAX_PLAYERS];
    if (bopl_shadow_packets(a->shadow, packets, BOPL_MAX_PLAYERS)!=(size_t)a->players) return;
    BoplPuffer *env=&a->env;
    for (int i=0; i<a->players; i++) {
        if (i==a->player) continue;
        uint16_t buttons=(uint16_t)(packets[i].buttons&15u);
        a->phase.actions[i].angle=packets[i].angle; a->phase.actions[i].reserved=0; a->phase.actions[i].buttons=buttons;
        a->phase.fresh[i]=1; a->phase.holds[i]=0;
        env->held[i]=buttons; env->hold_left[i]=0;
        for (int bit=0; bit<4; bit++) env->hold_run[i][bit]=(buttons&(1u<<bit))?a->hold_saved[i][bit]+1:0;
    }
}
/* Every other player's mask from `state` (the search samples their actions
 * under it); the agent's is bopl_agent_write_mask's. */
static void bopl_agent_write_masks(BoplAgent *a, const BoplRlState *state) {
    const BoplRlSlime *bodies[BOPL_MAX_PLAYERS];
    bopl_controlling_bodies(state, bodies);
    for (int i=0; i<a->players; i++) if (i!=a->player) bopl_write_mask_bodies(&a->env, i, bodies);
}

static void bopl_agent_decide(BoplAgent *a, const BoplRlState *before) {
    BoplPuffer *env=&a->env;
    memset(env->actions, 0, (size_t)a->players*BOPL_NUM_ATNS*sizeof(float));
    if (a->is_policy) {
        float *obs=env->observations+(size_t)a->player*BOPL_OBS_STRIDE;
        const unsigned char *mask=env->action_mask+(size_t)a->player*BOPL_LOGITS;
        bopl_policy_eval_step_raw(a->policy, obs, a->rstate, a->row, a->rnext);
        float *swap=a->rstate; a->rstate=a->rnext; a->rnext=swap;
        /* Head order as the trainer draws them: buttons first when the aim
         * head is conditioned on the sampled combo (bopl_aim.h), else aim,
         * buttons, hold. The button and hold logits do not depend on the combo. */
        bopl_policy_eval_game_logits(a->policy, a->row, NULL, a->decoder);
        int forced_now=a->forced;
        if (forced_now) {
            /* bopl_agent_force: the caller's decision, made legal under the
             * mask the policy saw (a latch keeps its buttons and the shortest
             * hold; a bow still held since the last decision is released). */
            int angle=a->forced_decision[0], buttons=a->forced_decision[1], hold=a->forced_decision[2], fixed=0;
            if (angle<0 || angle>=BOPL_ACT_AIM) { angle=0; fixed|=1; }
            if (buttons<0 || buttons>=BOPL_ACT_BUTTONS) { buttons=0; fixed|=2; }
            if (hold<0 || hold>=BOPL_ACT_HOLD) { hold=0; fixed|=4; }
            if (env->hold_left[a->player]>0) {
                if (buttons!=(int)env->held[a->player]) fixed|=8;
                buttons=(int)env->held[a->player];
                if (hold) fixed|=16;
                hold=0;
            } else if (!mask[BOPL_ACT_AIM+buttons]) {
                /* A banned button is one whose lone press is masked (the bow latch). */
                int banned=0;
                for (int bit=0; bit<4; bit++) if (!mask[BOPL_ACT_AIM+(1<<bit)]) banned|=1<<bit;
                buttons&=~banned; if (!mask[BOPL_ACT_AIM+buttons]) buttons=0;
                fixed|=32;
            }
            if (!mask[BOPL_ACT_AIM+BOPL_ACT_BUTTONS+hold]) { hold=0; fixed|=64; }
            a->decision[0]=angle; a->decision[1]=buttons; a->decision[2]=hold;
            a->forced_fixed=fixed; a->forced=0;
        } else if (a->aim_ar) {
            a->decision[1]=bopl_sample_head(a->decoder+BOPL_ACT_AIM, mask+BOPL_ACT_AIM, BOPL_ACT_BUTTONS, &a->rng);
            bopl_policy_eval_game_logits(a->policy, a->row, &a->decision[1], a->decoder);
            a->decision[0]=bopl_sample_head(a->decoder, mask, BOPL_ACT_AIM, &a->rng);
        } else {
            a->decision[0]=bopl_sample_head(a->decoder, mask, BOPL_ACT_AIM, &a->rng);
            a->decision[1]=bopl_sample_head(a->decoder+BOPL_ACT_AIM, mask+BOPL_ACT_AIM, BOPL_ACT_BUTTONS, &a->rng);
        }
        if (!forced_now) a->decision[2]=bopl_sample_head(a->decoder+BOPL_ACT_AIM+BOPL_ACT_BUTTONS, mask+BOPL_ACT_AIM+BOPL_ACT_BUTTONS, BOPL_ACT_HOLD, &a->rng);
        if (a->search && !forced_now) bopl_agent_search_decide(a, before);
        float *action=env->actions+(size_t)a->player*BOPL_NUM_ATNS;
        for (int h=0; h<3; h++) action[h]=(float)a->decision[h];
    }
    if (a->search) memcpy(a->hold_saved, env->hold_run, sizeof(a->hold_saved));
    bopl_step_begin_from(env, &a->phase, before);
    if (!a->is_policy) {
        /* Report what the bot chose (bopl_step_begin_from ran bopl_bot_decide). */
        a->decision[0]=(int)a->phase.actions[a->player].angle; a->decision[1]=(int)(a->phase.actions[a->player].buttons&15u);
        a->decision[2]=a->phase.holds[a->player];
    }
    a->open=1; a->tick=0; a->sampled=0; a->decisions++;
}

/* Roster handles delegate everything after open to the round's member. */
#define BOPL_MEMBER(a) ((a)&&(a)->members?(a)->members[(a)->current]:(a))

int bopl_agent_tick(BoplAgent *a, const BoplRlState *state, BoplRlAction *out) {
    if (a && a->members) return bopl_agent_tick(BOPL_MEMBER(a), state, out);
    if (out) memset(out, 0, sizeof(*out));
    if (!a || !state || !out || !a->armed) return -1;
    if ((int)state->header.player_count!=a->players) return -1;
    if (a->ended) return 1;
    BoplPuffer *env=&a->env;
    uint32_t e=state->header.episode_ticks;
    int terminal=(state->header.flags&BOPL_RL_TERMINAL)!=0;
    if (!a->primed) {
        if (e!=0) return -1;
        /* c_reset's bookkeeping from the episode's first state. */
        memset(env->returns, 0, sizeof(env->returns)); env->steps=0;
        memcpy(env->previous_telemetry, state->telemetry, sizeof(env->previous_telemetry));
        for (int i=0; i<a->players; i++) { env->deaths[i]=state->players[i].deaths; env->kills[i]=(uint32_t)bopl_opponent_kills(state, i); }
        memset(env->last_telemetry, 0, sizeof(env->last_telemetry));
        bopl_reset_observations(env, state);
        bopl_agent_write_mask(a, state);
        if (a->search) bopl_agent_write_masks(a, state);
        a->primed=1;
    }
    if (e!=a->expected) return -1;
    a->expected=e+1;
    if (a->open) {
        a->tick=(int)(e-a->phase.ticks);
        if (env->observation_delay && !a->sampled && (a->tick==env->repeat-1 || terminal)) { bopl_step_sample(env, state); a->sampled=1; }
        if (a->tick>=env->repeat || terminal) {
            if (env->observation_delay && !a->sampled) return -1;
            if (a->search) bopl_agent_map_humans(a, e);
            bopl_step_finish_from(env, &a->phase, state);
            bopl_agent_write_mask(a, state);
            if (a->search) bopl_agent_write_masks(a, state);
            a->open=0;
        }
    }
    if (terminal) { a->ended=1; return 1; }
    if (!a->open) bopl_agent_decide(a, state);
    *out=a->phase.actions[a->player];
    return 0;
}

/* RlObservation.cs / bopl_rl_state wire format: header, player_count players,
 * entity_count entities, slime_count slimes, player_count telemetry rows. */
int bopl_agent_tick_bytes(BoplAgent *a, const void *bytes, size_t length, BoplRlAction *out) {
    if (a && a->members) return bopl_agent_tick_bytes(BOPL_MEMBER(a), bytes, length, out);
    if (out) memset(out, 0, sizeof(*out));
    if (!a || !bytes || !out) return -1;
    if (length<sizeof(BoplRlHeader)) return -2;
    const unsigned char *p=bytes;
    BoplRlState *s=&a->decoded;
    memcpy(&s->header, p, sizeof(BoplRlHeader)); p+=sizeof(BoplRlHeader);
    uint32_t players=s->header.player_count, entities=s->header.entity_count, slimes=s->header.slime_count;
    if (players>BOPL_MAX_PLAYERS) return -2;
    size_t need=sizeof(BoplRlHeader)+(size_t)players*sizeof(BoplRlPlayer)+(size_t)entities*sizeof(BoplRlEntity)
               +(size_t)slimes*sizeof(BoplRlSlime)+(size_t)players*sizeof(BoplRlTelemetry);
    if (length!=need) return -2;
    memcpy(s->players, p, (size_t)players*sizeof(BoplRlPlayer)); p+=(size_t)players*sizeof(BoplRlPlayer);
    if (entities>a->ecap) { free(a->entities); a->entities=calloc(entities, sizeof(BoplRlEntity)); a->ecap=a->entities?entities:0; if (!a->entities) return -1; }
    if (slimes>a->scap) { free(a->slimes); a->slimes=calloc(slimes, sizeof(BoplRlSlime)); a->scap=a->slimes?slimes:0; if (!a->slimes) return -1; }
    memcpy(a->entities, p, (size_t)entities*sizeof(BoplRlEntity)); p+=(size_t)entities*sizeof(BoplRlEntity);
    memcpy(a->slimes, p, (size_t)slimes*sizeof(BoplRlSlime)); p+=(size_t)slimes*sizeof(BoplRlSlime);
    memcpy(s->telemetry, p, (size_t)players*sizeof(BoplRlTelemetry));
    s->entities=a->entities; s->slimes=a->slimes;
    return bopl_agent_tick(a, s, out);
}

void bopl_agent_force(BoplAgent *a, int angle, int buttons, int hold) {
    a=BOPL_MEMBER(a); if (!a) return;
    a->forced=1; a->forced_decision[0]=angle; a->forced_decision[1]=buttons; a->forced_decision[2]=hold;
}
int bopl_agent_forced_fixed(const BoplAgent *a) { a=BOPL_MEMBER(a); return a?a->forced_fixed:0; }
int bopl_agent_ability(const BoplAgent *a, int slot) { return a && slot>=0 && slot<3?a->ability[slot]:-1; }
int bopl_agent_warmup_ticks(const BoplAgent *a) { return a?a->warmup:-1; }
int bopl_agent_repeat(const BoplAgent *a) { return a?a->repeat:-1; }
int bopl_agent_observation_delay(const BoplAgent *a) { return a?a->delay:-1; }
int bopl_agent_max_episode_ticks(const BoplAgent *a) { return a?a->limit:-1; }
const char *bopl_agent_id(const BoplAgent *a) { return a?a->id:""; }  /* a roster reports "roster:<name>"; the round's member is in the roster log */
int bopl_agent_is_policy(const BoplAgent *a) { a=BOPL_MEMBER(a); return a?a->is_policy:0; }
const float *bopl_agent_observation(const BoplAgent *a) { a=BOPL_MEMBER(a); return a?a->env.observations+(size_t)a->player*BOPL_OBS_STRIDE:NULL; }
const unsigned char *bopl_agent_mask(const BoplAgent *a) { a=BOPL_MEMBER(a); return a?a->env.action_mask+(size_t)a->player*BOPL_LOGITS:NULL; }
const float *bopl_agent_logits(const BoplAgent *a) { a=BOPL_MEMBER(a); return a?a->decoder:NULL; }
void bopl_agent_decision(const BoplAgent *a, int out[3]) { a=BOPL_MEMBER(a); if (a && out) memcpy(out, a->decision, sizeof(a->decision)); else if (out) memset(out, 0, 3*sizeof(int)); }
int bopl_agent_decisions(const BoplAgent *a) { a=BOPL_MEMBER(a); return a?a->decisions:0; }
const char *bopl_agent_member_id(const BoplAgent *a) { a=BOPL_MEMBER(a); return a?a->id:""; }

/* ---- search API (bopl_agent.h) ---- */
static int bopl_agent_parse_budget(const char *text, int *k, int *n, int *depth, int *halving, int *latched, float *mix, float *scale) {
    *halving=0; *latched=1; *mix=0; *scale=1;
    char buffer[256]; snprintf(buffer, sizeof(buffer), "%s", text);
    char *save=NULL, *part=strtok_r(buffer, ",", &save);
    int *head[3]={k, n, depth};
    for (int i=0; i<3; i++, part=strtok_r(NULL, ",", &save)) {
        if (!part) return -1;
        char *end; long value=strtol(part, &end, 10);
        if (end==part || *end || value<1 || value>4096) return -1;
        *head[i]=(int)value;
    }
    for (; part; part=strtok_r(NULL, ",", &save)) {
        char *end;
        if (!strcmp(part, "h")) *halving=1;
        else if (!strncmp(part, "mix=", 4)) { *mix=strtof(part+4, &end); if (end==part+4 || *end) return -1; }
        else if (!strncmp(part, "vs=", 3)) { *scale=strtof(part+3, &end); if (end==part+3 || *end) return -1; }
        else if (!strncmp(part, "latched=", 8)) { *latched=atoi(part+8)!=0; }
        else return -1;
    }
    return 0;
}
static int bopl_agent_search_one(BoplAgent *a, BoplShadow *shadow, const char *budget, char *error, size_t capacity) {
    if (!a->is_policy || a->layout!=BOPL4_LAYOUT_VERSION || !a->checkpoint) {
        bopl_agent_error(error, capacity, "the search needs a policy v4 checkpoint (%s)", a->id); return -1;
    }
    if (a->players<2) { bopl_agent_error(error, capacity, "the search needs an opponent (players %d)", a->players); return -1; }
    int k, n, depth, halving, latched; float mix, scale;
    if (bopl_agent_parse_budget(budget, &k, &n, &depth, &halving, &latched, &mix, &scale)) {
        bopl_agent_error(error, capacity, "search budget '%s': expected k,n,depth[,h][,mix=M][,vs=V][,latched=0]", budget); return -1;
    }
    /* Every player's row in the checkpoint's layout and writer bits: the
     * search models each opponent with this checkpoint on its own row. */
    BoplPuffer *env=&a->env;
    for (int i=0; i<a->players; i++) { env->layout[i]=a->layout; bopl_set_ablate_of(env, i, a->ablate); }
    bopl_search_close(a->search);
    a->search=bopl_search_open_ext(env, a->checkpoint, a->checkpoint_count, a->hidden, a->layers, a->aim_fourier, a->aim_ar, a->shape, 13, k*n, 1);
    if (!a->search) { bopl_agent_error(error, capacity, "cannot open the search (%d players, %d rollouts)", a->players, k*n); return -1; }
    /* Training's reward scale, so returns match the value head (eval/search_policy.py). */
    if (bopl_search_configure(a->search, k, n, depth, halving, latched, 0.995f, 0.2883693f, -1.0f, mix, scale)) {
        bopl_search_close(a->search); a->search=NULL;
        bopl_agent_error(error, capacity, "search budget '%s' rejected (k <= %d)", budget, BOPL_SEARCH_MAX_K); return -1;
    }
    bopl_search_set_limit(a->search, (uint32_t)a->limit);
    if (!a->search_times) a->search_times=calloc(BOPL_SEARCH_SAMPLES, sizeof(float));
    a->shadow=shadow; a->search_live=0; a->search_note[0]=0; a->search_stop=-1;
    return 0;
}
int bopl_agent_search(BoplAgent *a, BoplShadow *shadow, const char *budget, char *error, size_t capacity) {
    if (error && capacity) error[0]=0;
    if (!a || !shadow || !budget) { bopl_agent_error(error, capacity, "bopl_agent_search: agent, shadow and budget required"); return -1; }
    if (!a->members) return bopl_agent_search_one(a, shadow, budget, error, capacity);
    int enabled=0;
    for (int i=0; i<a->count; i++) {
        char ignored[256];
        if (!bopl_agent_search_one(a->members[i], shadow, budget, ignored, sizeof(ignored))) enabled++;
    }
    if (!enabled) { bopl_agent_error(error, capacity, "no roster member is a policy v4 checkpoint"); return -1; }
    return 0;
}
int bopl_agent_search_active(const BoplAgent *a) { a=BOPL_MEMBER(a); return a && a->search && a->search_live; }
const char *bopl_agent_search_note(const BoplAgent *a) { a=BOPL_MEMBER(a); return a && a->search?a->search_note:""; }
static int bopl_float_order(const void *x, const void *y) { float a=*(const float*)x, b=*(const float*)y; return (a>b)-(a<b); }
int bopl_agent_search_stats(const BoplAgent *a, double *out, int capacity) {
    a=BOPL_MEMBER(a);
    if (!out || capacity<BOPL_AGENT_SEARCH_STATS) return -BOPL_AGENT_SEARCH_STATS;
    memset(out, 0, BOPL_AGENT_SEARCH_STATS*sizeof(double));
    if (!a || !a->search) return 0;
    double counters[5]={(double)a->search->rollouts_run, (double)a->search->steps_run, (double)a->search->forwards_run,
                        (double)a->search->searched, a->search->seconds};
    out[0]=(double)a->n_decisions; out[1]=(double)a->n_search; out[2]=(double)a->n_raw;
    out[3]=a->search_seconds; out[4]=a->search_max;
    if (a->search_samples) {
        float *sorted=malloc((size_t)a->search_samples*sizeof(float));
        if (sorted) {
            memcpy(sorted, a->search_times, (size_t)a->search_samples*sizeof(float));
            qsort(sorted, (size_t)a->search_samples, sizeof(float), bopl_float_order);
            out[5]=sorted[(a->search_samples-1)/2];
            out[6]=sorted[(int)((a->search_samples-1)*0.95)];
            out[7]=sorted[(int)((a->search_samples-1)*0.99)];
            free(sorted);
        }
    }
    out[8]=counters[0]; out[9]=counters[1]; out[10]=counters[2]; out[11]=counters[3];
    out[12]=(double)a->search_stop;
    out[13]=(double)a->search_live;
    return BOPL_AGENT_SEARCH_STATS;
}
void bopl_agent_set_map(BoplAgent *a, uint32_t map) {
    if (!a) return;
    if (a->members) { for (int i=0; i<a->count; i++) bopl_agent_set_map(a->members[i], map); return; }
    a->env.config.map=map;
}
