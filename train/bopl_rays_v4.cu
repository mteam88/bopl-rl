// The GPU writer of the v4 row's terrain block and rays (bopl_rays_v4.h):
// rows the env workers shipped with a scene (pack modes 2 and 3,
// bopl_obs_pack.h) get them here, bit for bit what bopl4f_write gives on the
// CPU.
//
// Its own translation unit, built with -fmad=false (train/build.py): no
// multiply-add contraction anywhere in it, as the CPU writer is built
// without; the policy's kernels keep their FMAs. sqrt and division go through
// __fsqrt_rn / __fdiv_rn (bopl4f_sqrt, bopl4f_div).
//
// Built for latency: the trainer launches a few hundred rows per buffer step,
// so a row's critical path is the cost, not the throughput. One block per
// row, the scene in shared memory, BR4_LANES threads per ray splitting each
// step's walls (and the surfaces' circles) between them. The CPU writer's
// march groups (each culled at its own reach, bopl4f_march_group) run
// concurrently where they do not depend on each other:
//   warps 0-4  the fan with the drop and ceiling probes (the probes count
//              toward its reach; warp 7 marches them)
//   warps 5-6  the dash rays, then their falls (whether or not the drop
//              probe leaves them needed: speculative), then, given the drop
//              probe, the edge probes and the terrain block
//   warp 7     the single SDFs (edge walls, the body's SDF and gradient, the
//              lethal distance), the drop and ceiling probes (16 lanes a
//              probe) once the fan's reach is in, then the aim and line of
//              sight, or layout v4.4's line to the enemy (br4_line)
// (the edge probes ran after a join of the whole block, behind the fan's
// slowest warp, which no longer waits for them). Exact: a group's
// reach and each step's SDF are minima / maxima of floats that are never NaN
// or -0 (bopl4f_box), so any order gives the CPU's bits; the surfaces' and
// lethal_at's first strict minimum reduce as (value, index).
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include "bopl_layout.h"
#include "bopl_obs_pack.h"
#include "bopl_rows_v4.h"

constexpr int BR4_LANES = 4;                                      // threads per ray
constexpr int BR4_FAN_SLOTS = 40;                                 // the fan's rays and the two probes
constexpr int BR4_FAN_THREADS = BR4_FAN_SLOTS * BR4_LANES;        // warps 0-4
constexpr int BR4_DASH_THREADS = 16 * BR4_LANES;                  // warps 5-6
constexpr int BR4_MISC = BR4_FAN_THREADS + BR4_DASH_THREADS;      // warp 7's first thread
constexpr int BR4_RAYS_THREADS = BR4_MISC + 32;
constexpr int BR4_WALLS = 2 * BOPL4F_WALLS;
static_assert(BR4_FAN_SLOTS >= BOPL4F_GROUP, "a slot per ray of the fan");
static_assert(BR4_FAN_THREADS % 32 == 0 && BR4_DASH_THREADS % 32 == 0, "groups are whole warps");
static_assert(BR4_DASH_THREADS == 16 * BR4_LANES, "the 16 edge probes on the dash warps");
static_assert(32 % BR4_LANES == 0 && 2 * BR4_LANES <= 8, "a ray's lanes in one warp; the aim's two rays in lanes 0-7");
// Named barriers (0 is __syncthreads) and reach slots, one per march group.
enum { BR4_FAN = 1, BR4_DASH = 2, BR4_FALL = 3, BR4_AIM = 4, BR4_EDGE = 5, BR4_GROUPS = 6 };

__constant__ Bopl4Dirs br4_dirs;

struct Br4Walls {
    // Every wall as a rotated one (aligned: right (1, 0), up (0, 1); the same
    // bits, see br4_wall_sdf), in the order of their cull keys: a wall's SDF
    // at the body, -inf for one every group keeps (a skewed wall; a NaN SDF,
    // which bopl4f_cull keeps too). A group's culled walls (bopl4f_cull: the
    // keys at or below its reach) are then the first n, and the march's
    // walls are contiguous; past the walls the keys are +inf.
    float4 c[BR4_WALLS], u[BR4_WALLS];          // (cx, cy, rx, ry), (ux, uy, ex, ey)
    float radius[BR4_WALLS], key[BR4_WALLS];
    unsigned char index[BR4_WALLS];             // the wall's index in lethal_at's order (aligned walls first)
};
// A shipped scene's words at most (bopl4f_scene_words), and raw's size: what
// it took when a slot was 2048 floats, which holds four blocks an SM.
// 2026-10-08 (fwd_bench, 32 SMs): sized to the scene (15.2 KB a block) six
// fit and with 4 streams the rays crowd the other kernels, 4 streams +2.3 us
// (1 stream -0.5 us); five +0.6 us, three +8 us.
constexpr int BR4_SCENE_WORDS = BOPL4F_SCENE_HEAD + 9 * BOPL4F_WALLS + 6 * BOPL4F_CIRCLES, BR4_RAW_WORDS = 2048 - BOPL4_PACK_HEADER;
static_assert(BR4_RAW_WORDS >= BR4_SCENE_WORDS, "raw holds a scene");
struct Br4Shared {
    // The scene's words from the slot (modes 2, 3), one coalesced read; then the walls' keys unsorted.
    float raw[BR4_RAW_WORDS];
    Bopl4Scene s;
    Br4Walls w;
    // Per circle what no ray changes: its offset from the body (px, py), px * px + py * py and its radius squared,
    // padded for the surfaces' unrolled reads.
    float4 circle[BOPL4F_CIRCLES + 4 * BR4_LANES];
    unsigned reach[BR4_GROUPS];                 // a group's reach, as the bits of a non-negative float
    unsigned fan_cull;                          // the fan's cull bound (its reach + 0.1, positive) once final; 0 before
    float probes[2], sdf_at[5], lethal, aim_out[2][BOPL4_RAY_FEATURES];
    int hit[16], edge_drop[16], dash_landing;
};
static_assert(sizeof(Br4Shared) <= 48 * 1024, "static shared memory");
static_assert(BR4_SCENE_WORDS >= BR4_WALLS, "the walls' keys fit raw");
static_assert(BR4_RAYS_THREADS >= BR4_WALLS && BR4_WALLS % 32 == 0, "a thread per wall; the keys in whole warps");
static_assert(offsetof(Bopl4StateHead, words) == BOPL4_PACK_STATE_WORDS * 4, "the unpack reads a mode-4 slot's length there");

__device__ __forceinline__ void br4_bar(int id, int threads) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory"); }
__device__ __forceinline__ void br4_arrive(int id, int threads) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(threads) : "memory"); }
__device__ __forceinline__ void br4r_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void br4r_pdl_release() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
static inline bool br4r_pdl_supported() {
    static int ok = -1;
    if (ok < 0) {
        int dev = 0, major = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        ok = (major >= 9) ? 1 : 0;
    }
    return ok != 0;
}
template <typename... KArgs, typename... Args>
static void br4r_launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args&&... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
    cudaLaunchAttribute attr = {};
    if (br4r_pdl_supported()) {
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization; attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr; cfg.numAttrs = 1;
    }
    cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, args...);
    if (e != cudaSuccess) { fprintf(stderr, "br4r_launch_pdl: %s\n", cudaGetErrorString(e)); abort(); }
}
__device__ __forceinline__ int br4_bar_or(int id, int threads, int p) {
    int out;
    asm volatile("{ .reg .pred q, r; setp.ne.s32 q, %1, 0; bar.red.or.pred r, %2, %3, q; selp.s32 %0, 1, 0, r; }"
                 : "=r"(out) : "r"(p), "r"(id), "r"(threads) : "memory");
    return out;
}
// The shuffle mask of this thread's ray (its L lanes).
template <int L = BR4_LANES>
__device__ __forceinline__ unsigned br4_ray_mask() {
    return ((1u << L) - 1u) << ((threadIdx.x & 31) & ~(L - 1));
}

// bopl4f_rot_sdf of unified wall j. For an aligned wall px*1 + py*0 is px
// (+-0 added; fabsf drops the sign of a zero) and so equals bopl4f_axis_sdf.
__device__ __forceinline__ float br4_wall_sdf(const Br4Shared& sh, int j, float x, float y) {
    const float4 c = sh.w.c[j], u = sh.w.u[j];
    const float px = x - c.x, py = y - c.y;
    const float lx = px * c.z + py * c.w, ly = px * u.x + py * u.y;
    return bopl4f_box(fabsf(lx) - u.z, fabsf(ly) - u.w, sh.w.radius[j]);
}

// The scene from its packed form (bopl4f_scene_write), by the whole block:
// the slot's words from the scene on (as many as a scene can take, to the
// slot's end) copied in one pass (one memory round trip: every load in flight
// before any store; a load and its store an iteration took eight round trips,
// ~3 us), then taken apart in shared memory.
__device__ static void br4_scene_load(const float* __restrict__ slot, int at, Br4Shared& sh) {
    constexpr int T = BR4_RAYS_THREADS, NL = (BR4_SCENE_WORDS + T - 1) / T;
    const int n = min(BOPL4_PACK_P - at, BR4_SCENE_WORDS);
    float v[NL];
    #pragma unroll
    for (int t = 0; t < NL; t++) if (t * T + (int)threadIdx.x < n) v[t] = slot[at + t * T + threadIdx.x];
    #pragma unroll
    for (int t = 0; t < NL; t++) if (t * T + (int)threadIdx.x < n) sh.raw[t * T + threadIdx.x] = v[t];
    __syncthreads();
    const float* in = sh.raw;
    Bopl4Scene* s = &sh.s;
    const int32_t* w = (const int32_t*)in;
    const int na = w[1], nr = w[2], nc = w[3];
    if (threadIdx.x == 0) {
        s->flags = w[0]; s->axis_count = na; s->rot_count = nr; s->circle_count = nc;
        s->x = in[4]; s->y = in[5]; s->svx = in[6]; s->svy = in[7]; s->water_top = in[8];
        s->aim_dx = in[9]; s->aim_dy = in[10]; s->enemy_x = in[11]; s->enemy_y = in[12];
        s->geo_scale = in[13]; s->geo_ts = in[14]; s->geo_sin = in[15]; s->geo_cos = in[16];
        s->geo_meta = ((const uint32_t*)in)[17];
        const uint32_t* m = (const uint32_t*)in + 18;
        s->axis_lethal = m[0] | (uint64_t)m[1] << 32; s->rot_lethal = m[2] | (uint64_t)m[3] << 32; s->rot_skew = m[4] | (uint64_t)m[5] << 32;
    }
    in += BOPL4F_SCENE_HEAD;
    float* axis[5] = {s->axis_cx, s->axis_cy, s->axis_ex, s->axis_ey, s->axis_radius};
    float* rot[9] = {s->rot_cx, s->rot_cy, s->rot_rx, s->rot_ry, s->rot_ux, s->rot_uy, s->rot_ex, s->rot_ey, s->rot_radius};
    float* circles[5] = {s->cx, s->cy, s->cr, s->cvx, s->cvy};
    for (int f = 0; f < 5; f++, in += na) for (int i = threadIdx.x; i < na; i += blockDim.x) axis[f][i] = in[i];
    for (int f = 0; f < 9; f++, in += nr) for (int i = threadIdx.x; i < nr; i += blockDim.x) rot[f][i] = in[i];
    for (int f = 0; f < 5; f++, in += nc) for (int i = threadIdx.x; i < nc; i += blockDim.x) circles[f][i] = in[i];
    for (int i = threadIdx.x; i < nc; i += blockDim.x) s->cclass[i] = ((const int32_t*)in)[i];
    __syncthreads();
}
// The walls unified for the marches, sorted by their cull keys (their SDFs
// at the body, the anchors): thread j wall j, its rank among the keys, ties
// by index. The circles' terms of bopl4f_surfaces that no ray changes.
__device__ static void br4_scene_prepare(Br4Shared& sh) {
    const Bopl4Scene* s = &sh.s;
    const int na = s->axis_count, n = na + s->rot_count, j = threadIdx.x;
    const float inf = __int_as_float(0x7f800000);
    if (j < BR4_GROUPS) sh.reach[j] = 0u;
    if (j == BR4_GROUPS) sh.fan_cull = 0u;
    for (int i = j; i < s->circle_count; i += blockDim.x) {
        const float px = s->cx[i] - s->x, py = s->cy[i] - s->y;
        sh.circle[i] = make_float4(px, py, px * px + py * py, s->cr[i] * s->cr[i]);
    }
    float key = inf;
    if (j < na) {
        const float a = bopl4f_axis_sdf(s, j, s->x, s->y);
        key = a != a ? -inf : a;
    } else if (j < n) {
        const int k = j - na;
        const float a = bopl4f_rot_sdf(s, k, s->x, s->y);
        key = ((s->rot_skew >> k) & 1ull) || a != a ? -inf : a;
    }
    if (j < n) sh.raw[j] = key;
    else if (j < BR4_WALLS) sh.w.key[j] = inf;
    __syncthreads();
    if (j < n) {
        int rank = 0;
        for (int k = 0; k < n; k++) { const float o = sh.raw[k]; rank += o < key || (o == key && k < j); }
        float4 c, u;
        float radius;
        if (j < na) {
            c = make_float4(s->axis_cx[j], s->axis_cy[j], 1.0f, 0.0f); u = make_float4(0.0f, 1.0f, s->axis_ex[j], s->axis_ey[j]);
            radius = s->axis_radius[j];
        } else {
            const int k = j - na;
            c = make_float4(s->rot_cx[k], s->rot_cy[k], s->rot_rx[k], s->rot_ry[k]); u = make_float4(s->rot_ux[k], s->rot_uy[k], s->rot_ex[k], s->rot_ey[k]);
            radius = s->rot_radius[k];
        }
        sh.w.c[rank] = c; sh.w.u[rank] = u; sh.w.radius[rank] = radius; sh.w.key[rank] = key; sh.w.index[rank] = (unsigned char)j;
    }
    __syncthreads();
}

// ---- The row from its state (pack mode 4): bopl4_encode_rows ----
// bopl_encode_v4_row's passes for BR4E_ROWS rows per block, every feature
// from the functions the CPU writer calls (bopl_rows_v4.h), so the row is its
// bits. A GPU thread runs its instructions in order at tens of cycles each
// (FP64 at 1/64 rate: a dependent DFMA is ~63 cycles, a division or square
// root ~650), so the work is cut into short independent items over many
// threads, one kind of item per warp (a warp runs one function):
//   S   a warp per row, beside P1 and P2 (only P3 reads it):
//       bopl4_scene_entity's steps, the classes a lane an entity, a wall's
//       axes two lanes a wall (a square root and two quotients each), then
//       the wall in its first lane
//   P1  the other threads, per (row, entity): the circle; per (row,
//       entity): kept, the distance and the counts (integers: any
//       order sums alike); per (row, slime): its circle and what the slime
//       pass needs of it (bopl4_slime_seen); per (row, player): its
//       controlling body and the player as the primary enemy's candidate
//       (a named barrier among these threads ends it)
//   P2  per row (two warps): the primary enemy, then the observer, its body,
//       the scene's head and the nearby slimes (a lane a slime, at its rank),
//       and the slots (likewise), from P1's; per (row, entity): the
//       nearest, every kept entity at its rank by (distance, index), which is
//       bopl_nearest's stable order, the ranks below BOPL4_ENTITIES kept (of
//       a state's up to BOPL4_STATE_ENTITIES), unless a distance is NaN, when
//       the row runs bopl_nearest as written
//   P3  (every thread) a warp per row places the scene's circles (the nearest entities',
//       then the nearby slimes', by a ballot's prefix), a warp per row its
//       walls (the first BOPL4F_WALLS candidates in entity order, likewise)
//       and water; the unused set slots zeroed; then what the row items
//       (br4_items) read goes to global memory.
// The previous and critic blocks come from the slot as the host wrote them,
// except critic 43 and 44, which read the opponent block. The scene goes to
// the row's Bopl4Scene in global memory for the rays.
// The scene's warps (one a row) and the others.
constexpr int BR4E_ROWS = 1, BR4E_SCENE = 32 * BR4E_ROWS, BR4E_REST = 128, BR4E_THREADS = BR4E_SCENE + BR4E_REST;
constexpr int BR4E_SEGS = 7, BR4E_KINDS = 4;
static_assert(BR4E_SCENE % 32 == 0, "the scene's warps are whole");
static_assert(BR4E_REST >= 3 * 32 && BR4E_ROWS <= 32, "P2's warps");
// What the row items (br4_items) read of a row, left in global memory by
// bopl4_encode_rows; enemy.player points into this st.
struct Br4Meta {
    BoplRlState st;                             // header and players; entities and slimes point into the slot
    Bopl4Enemy enemy;
    const BoplRlSlime *controller, *enemy_controller;
    const float* trig;                          // sinf, cosf per slime
    float* out;
    double x, y, vx, vy, enemy_dx, enemy_dy;
    Bopl4Counts c;
    int a, ablation, flags, max_ticks, slime_count, slot_count;
    uint32_t nearest[BOPL4_ENTITIES], nearby[BOPL4_SLIMES], slots[BOPL4_SLOTS];
};
static_assert(sizeof(Br4Meta) % 8 == 0, "copied by words");
struct Br4ERow : Br4Meta {
    const unsigned char* sectors;               // per entity
    Bopl4Scene* scene;
    int E, S, P, time_stop, nan, delay_ticks;
    float aim_dx, aim_dy;
    const BoplRlSlime* bodies[BOPL4_PLAYERS];   // per player: bopl_controlling_slime
    Bopl4Enemy candidate[BOPL4_PLAYERS];        // per player: bopl4_enemy_candidate
    double candidate_distance[BOPL4_PLAYERS], body_vx[BOPL4_PLAYERS], body_vy[BOPL4_PLAYERS];
    int is_candidate[BOPL4_PLAYERS];
    Bopl4SlimeSeen seen[BOPL4_SLIMES];
    double distance[BOPL4_STATE_ENTITIES], top[BOPL4_STATE_ENTITIES];
    unsigned long long dkey[BOPL4_STATE_ENTITIES];   // per entity: its distance's br4e_key if kept, else past every kept one's
    float wall[BOPL4_STATE_ENTITIES][9], ecirc[BOPL4_STATE_ENTITIES][5], scirc[BOPL4_SLIMES][5];
    int32_t ecls[BOPL4_STATE_ENTITIES], scls[BOPL4_SLIMES];
    unsigned char kept[BOPL4_STATE_ENTITIES], kind[BOPL4_STATE_ENTITIES], lethal[BOPL4_STATE_ENTITIES], skew[BOPL4_STATE_ENTITIES],
                  ehas[BOPL4_STATE_ENTITIES], shas[BOPL4_SLIMES];
};
struct Br4EShared {
    Br4ERow row[BR4E_ROWS];
    int valid[BR4E_ROWS];
    int off[BR4E_KINDS * BR4E_ROWS + 1], cnt[BR4E_KINDS * BR4E_ROWS];   // P1's items: kind-major, then row; off[last] the end
    unsigned long long slot_key[BR4E_ROWS][3 * BOPL4_SLIMES];             // P2's slot candidates in index order
    unsigned short slot_index[BR4E_ROWS][3 * BOPL4_SLIMES];
    unsigned char walls[BR4E_ROWS][BOPL4_STATE_ENTITIES];                 // the scene's wall candidates in entity order
};
static_assert(BOPL4_SLIMES <= 32, "P2's slime pass a lane a slime");
static_assert(sizeof(Br4EShared) <= 48 * 1024, "static shared memory");
static_assert(BOPL4_PLAYERS == 6, "BoplRlState holds six players");

// The order of a non-NaN double as an integer, -0 as +0 (they compare equal).
__device__ __forceinline__ unsigned long long br4e_key(double d) {
    unsigned long long u = (unsigned long long)__double_as_longlong(d);
    if (u == 0x8000000000000000ull) u = 0ull;
    return (u >> 63) ? ~u : u | 0x8000000000000000ull;
}
// The OR of v over the warp.
__device__ __forceinline__ unsigned long long br4e_or(unsigned long long v) {
    #pragma unroll
    for (int o = 16; o; o >>= 1) v |= __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void __launch_bounds__(BR4E_THREADS, 4) bopl4_encode_rows(const float* __restrict__ packed, float* __restrict__ dense, int rows,
                                                                Bopl4Scene* __restrict__ scenes, Br4Meta* __restrict__ metas,
                                                                int* __restrict__ counts) {
    __shared__ Br4EShared sh;
    br4r_pdl_wait();
    const int t = threadIdx.x, r0 = blockIdx.x * BR4E_ROWS, warp = t >> 5, lane = t & 31;
    // P0: the slots' heads, and P1's items.
    if (t < BR4E_ROWS) {
        const int r = r0 + t;
        Br4ERow& w = sh.row[t];
        const float* slot = packed + (long)r * BOPL4_PACK_P;
        const int valid = r < rows && ((const unsigned*)slot)[0] == BOPL4_PACK_MODE_STATE;
        sh.valid[t] = valid;
        w.E = w.S = w.P = 0;
        if (valid) {
            const Bopl4StateHead* head = (const Bopl4StateHead*)slot;
            w.a = (int)head->player; w.ablation = (int)head->ablation; w.flags = (int)head->flags; w.max_ticks = (int)head->max_episode_ticks;
            w.E = (int)head->entity_count; w.S = (int)head->slime_count; w.delay_ticks = (int)head->delay_ticks;
            w.aim_dx = head->aim_dx; w.aim_dy = head->aim_dy; w.enemy_dx = head->enemy_dx; w.enemy_dy = head->enemy_dy;
            const BoplRlHeader* header = (const BoplRlHeader*)(slot + BOPL4_STATE_OFFSET);
            w.P = header->player_count < BOPL4_PLAYERS ? (int)header->player_count : BOPL4_PLAYERS;
            const BoplRlEntity* entities = (const BoplRlEntity*)(slot + BOPL4_STATE_OFFSET + BOPL4_STATE_BASE_WORDS);
            const BoplRlSlime* slimes = (const BoplRlSlime*)(entities + w.E);
            w.st.entities = entities; w.st.slimes = slimes;
            w.trig = (const float*)(slimes + w.S);
            w.sectors = (const unsigned char*)(w.trig + 2 * w.S);
            w.out = dense + (long)r * BOPL_OBS_STRIDE;
            w.scene = scenes + r;
            for (int i = 0; i < (int)(sizeof(w.c) / 4); i++) ((int32_t*)&w.c)[i] = 0;   // words: memset would store bytes
            w.time_stop = BOPL4_STATE_ENTITIES; w.nan = 0;
        }
    }
    __syncthreads();
    if (t == 0) {
        int n = 0;
        for (int q = 0; q < BR4E_KINDS; q++) {
            n = (n + 31) & ~31;
            for (int lr = 0; lr < BR4E_ROWS; lr++) {
                const Br4ERow& w = sh.row[lr];
                const int c = q < 2 ? w.E : q == 2 ? w.S : w.P;
                sh.off[q * BR4E_ROWS + lr] = n; sh.cnt[q * BR4E_ROWS + lr] = c;
                n += c;
            }
        }
        sh.off[BR4E_KINDS * BR4E_ROWS] = n;
    }
    // The header and players; the previous and critic blocks as the host wrote them.
    for (int i = t; i < BR4E_ROWS * BOPL4_STATE_BASE_WORDS; i += BR4E_THREADS) {
        const int lr = i / BOPL4_STATE_BASE_WORDS, j = i % BOPL4_STATE_BASE_WORDS;
        if (sh.valid[lr]) ((float*)&sh.row[lr].st)[j] = packed[(long)(r0 + lr) * BOPL4_PACK_P + BOPL4_STATE_OFFSET + j];
    }
    constexpr int FIXED = BOPL4_PREVIOUS + BOPL4_PRIVILEGED;
    for (int i = t; i < BR4E_ROWS * FIXED; i += BR4E_THREADS) {
        const int lr = i / FIXED, j = i % FIXED;
        if (sh.valid[lr])
            sh.row[lr].out[j < BOPL4_PREVIOUS ? BOPL4_OBS_PREVIOUS_OFFSET + j : BOPL4_OBS_PRIVILEGED_OFFSET + j - BOPL4_PREVIOUS] =
                packed[(long)(r0 + lr) * BOPL4_PACK_P + BOPL4_STATE_FIXED_OFFSET + j];
    }
    __syncthreads();

    if (t < BR4E_SCENE) {
        // The row's part of the scene (walls and water), beside P1 and P2 (only P3 reads it): bopl4_scene_entity's
        // steps on one warp a row, so each FP64 sequence issues once for all of the row's walls (an FP64
        // instruction takes the pipe a whole warp at a time, however few of its lanes run): the classes a lane an
        // entity, the walls listed in entity order by ballots; their axes' lengths and unit vectors two lanes a wall
        // (its right and up axes); then bopl4_scene_wall in the wall's first lane.
        Br4ERow& w = sh.row[warp];
        if (sh.valid[warp]) {
            unsigned char* list = sh.walls[warp];
            int nw = 0;
            for (int k0 = 0; k0 < w.E; k0 += 32) {
                const int k = k0 + lane;
                int kind = BOPL4_SCENE_NONE;
                if (k < w.E) {
                    double top = 0.0;
                    kind = bopl4_scene_class(&w.st.entities[k], &top, w.ablation);
                    w.kind[k] = (unsigned char)kind; w.top[k] = top; w.lethal[k] = 0; w.skew[k] = 0;
                }
                const unsigned walls = __ballot_sync(0xffffffffu, kind == BOPL4_SCENE_WALL);
                if (kind == BOPL4_SCENE_WALL) list[nw + __popc(walls & ((1u << lane) - 1u))] = (unsigned char)k;
                nw += __popc(walls);
            }
            __syncwarp();
            for (int c0 = 0; c0 < 2 * nw; c0 += 32) {
                const int c = c0 + lane, on = c < 2 * nw, k = on ? list[c >> 1] : 0;
                const BoplRlEntity* e = &w.st.entities[k];
                double length = 0.0, ax = 0.0, ay = 0.0;   // the axis' length and, over 1e-6, its unit vector
                if (on) {
                    const int64_t fx = c & 1 ? e->up_x : e->right_x, fy = c & 1 ? e->up_y : e->right_y;
                    if (fx == 0 || fy == 0) {
                        // Along x or y (55% of the axes): the square root of x * x + 0 is |x| (in binary floating
                        // point the correctly rounded root of RN(x * x) is |x|; a nonzero bopl_fix is at least
                        // 2^-32, far from underflow) and the quotients are +-1 or +0: no FP64 root or division.
                        length = fabs(bopl_fix(fx == 0 ? fy : fx));
                        if (length > 1e-6) { ax = fx == 0 ? 0.0 : fx > 0 ? 1.0 : -1.0; ay = fy == 0 ? 0.0 : fy > 0 ? 1.0 : -1.0; }
                    } else {
                        const double x = bopl_fix(fx), y = bopl_fix(fy);
                        length = bopl4_axis_length(x, y);
                        if (length > 1e-6) { ax = x / length; ay = y / length; }
                    }
                }
                const double ey = __shfl_down_sync(0xffffffffu, length, 1), upx = __shfl_down_sync(0xffffffffu, ax, 1),
                             upy = __shfl_down_sync(0xffffffffu, ay, 1);
                if (on && !(c & 1)) {
                    const double ex = length;
                    double rx, ry, ux, uy;
                    if (ex > 1e-6) { rx = ax; ry = ay; } else { rx = 1; ry = 0; }
                    if (ey > 1e-6) { ux = upx; uy = upy; } else { ux = -ry; uy = rx; }
                    int lethal = 0, skew = 0;
                    w.kind[k] = (unsigned char)bopl4_scene_wall(e, rx, ry, ux, uy, ex, ey, w.wall[k], &lethal, &skew);
                    w.lethal[k] = (unsigned char)lethal; w.skew[k] = (unsigned char)skew;
                }
            }
        }
    } else {
        const int u = t - BR4E_SCENE, uwarp = u >> 5;   // the thread and warp among the others
        // P1
        for (int i = u; i < sh.off[BR4E_KINDS * BR4E_ROWS]; i += BR4E_REST) {
            int at = 0;
            while (sh.off[at + 1] <= i) at++;
            const int q = at / BR4E_ROWS, k = i - sh.off[at];
            if (k >= sh.cnt[at]) continue;   // the padding to the next kind's warp
            Br4ERow& w = sh.row[at % BR4E_ROWS];
            const BoplRlState* state = &w.st;
            const BoplRlPlayer* self = &state->players[w.a];
            if (q == 0) {
                // Entity k's circle.
                const BoplRlEntity* entity = &state->entities[k];
                int32_t cls = 0;
                w.ehas[k] = (unsigned char)bopl4_entity_circle(entity, self, w.ecirc[k], &cls, w.ablation);
                w.ecls[k] = cls;
            } else if (q == 1) {
                // The entity pass.
                const BoplRlEntity* entity = &state->entities[k];
                const int kept = bopl4_entity_kept(state, (uint32_t)k, self->id);
                w.kept[k] = (unsigned char)kept;
                unsigned long long key = ~0ull;   // above every non-NaN double's
                if (kept) {
                    const double distance = bopl4_rank_distance(entity, bopl_surface_distance(entity, bopl_fix(self->x), bopl_fix(self->y)), w.ablation);
                    w.distance[k] = distance;
                    key = br4e_key(distance);
                    if (distance != distance) w.nan = 1;
                    atomicAdd(&w.c.active_count, 1);
                    const uint32_t source = entity->reserved[0];
                    if (source > 0 && source <= BOPL_ABILITY_COUNT) atomicAdd(&w.c.source_counts[source - 1], 1);
                    if (entity->inverse_mass > 0) {
                        atomicAdd(&w.c.n_nonstatic, 1);
                        atomicAdd(&w.c.sectors[w.sectors[k]], 1);
                    }
                    if (entity->flags & BOPL_ENTITY_PICKUP) atomicAdd(&w.c.n_pickup, 1);
                    if (state->header.player_time_scale == 0 && (entity->flags & BOPL_ENTITY_TIMER_KNOWN) && entity->clock_rate > 0)
                        atomicMin(&w.time_stop, k);
                }
                w.dkey[k] = key;
            } else if (q == 2) {
                // Slime k: its circle, what the slime pass needs of it.
                const BoplRlSlime* slime = &state->slimes[k];
                int32_t cls = 0;
                w.shas[k] = (unsigned char)bopl4_slime_circle(state, slime, self, w.scirc[k], &cls);
                w.scls[k] = cls;
                bopl4_slime_seen(state, slime, self, bopl_fix(self->x), bopl_fix(self->y), &w.seen[k]);
            } else {
                // Player k: its controlling body and its velocity, and the player as the primary enemy's candidate.
                const BoplRlPlayer* player = &state->players[k];
                const int hidden = bopl_spatial_hidden(state, player->id, self->id);
                const BoplRlSlime* body = bopl_controlling_slime(state, player->id, bopl_fix(player->x), bopl_fix(player->y));
                w.bodies[k] = body;
                w.body_vx[k] = body ? bopl_fix(body->vx) : 0.0; w.body_vy[k] = body ? bopl_fix(body->vy) : 0.0;
                w.is_candidate[k] = bopl4_enemy_candidate(state, self, bopl_fix(self->x), bopl_fix(self->y), (uint32_t)k, hidden, body,
                                                          &w.candidate[k], &w.candidate_distance[k]);
            }
        }
        br4_bar(1, BR4E_REST);

        // P2
        if (uwarp < 2) {
            for (int lr = 0; lr < BR4E_ROWS; lr++) {
                if (!sh.valid[lr]) continue;
                Br4ERow& w = sh.row[lr];
                // The primary enemy, in both warps: bopl4_enemy_consider over the candidates in player order
                // takes the first of the known ones (else of all) at the least distance, and a distance (a sum
                // of squares) is never NaN, so its key orders it.
                int best = -1, best_known = 0;
                unsigned long long best_key = 0ull;
                for (int i = 0; i < w.P; i++) {
                    if (!w.is_candidate[i]) continue;
                    const int known = w.candidate[i].known;
                    const unsigned long long key = br4e_key(w.candidate_distance[i]);
                    if (best < 0 || known > best_known || (known == best_known && key < best_key)) { best = i; best_known = known; best_key = key; }
                }
                const BoplRlSlime* controller = w.bodies[w.a];
                const BoplRlSlime* enemy_controller = best >= 0 ? w.bodies[best] : NULL;
                // bopl4_slime_pass_of's two lists, a lane a slime: each is bopl_nearest's bounded stable
                // order, an entry at its rank by (key, index) (the distances and priorities are sums of squares
                // and constants, never NaN), kept below the capacity. Warp 0 the nearby slimes, warp 1 the slots.
                const int S = w.S, i = lane;
                const Bopl4SlimeSeen& seen = w.seen[i < S ? i : 0];
                if (uwarp == 0) {
                    const int visible = i < S && !seen.hidden;
                    const unsigned vm = __ballot_sync(0xffffffffu, visible);
                    const unsigned long long key = visible ? br4e_key(seen.distance) : 0ull;
                    int rank = 0;
                    for (int j = 0; j < S; j++) {
                        const unsigned long long o = __shfl_sync(0xffffffffu, key, j);
                        rank += (vm >> j & 1u) && (o < key || (o == key && j < i));
                    }
                    if (visible) w.nearby[rank] = (uint32_t)i;
                    if (lane == 0) {
                        // The observer, its body, the primary enemy, the scene's head.
                        const BoplRlPlayer* self = &w.st.players[w.a];
                        const double self_x = bopl_fix(self->x), self_y = bopl_fix(self->y);
                        w.x = self_x; w.y = self_y; w.controller = controller;
                        w.vx = w.body_vx[w.a]; w.vy = w.body_vy[w.a];
                        Bopl4Enemy enemy{};   // zero, as bopl4_primary_enemy's memset (in registers)
                        if (best >= 0) enemy = w.candidate[best];
                        w.enemy = enemy; w.enemy_controller = enemy_controller;
                        w.slime_count = w.c.visible_slimes = __popc(vm);   // at most BOPL4_SLIMES
                        bopl4_scene_head(w.scene, w.ablation, self_x, self_y, w.vx, w.vy, (w.flags & BOPL4_STATE_AIMED) != 0, w.aim_dx, w.aim_dy, &w.enemy);
                        float self_sin = 0.0f, self_cos = 0.0f;
                        if (controller) {
                            const int ci = (int)(controller - w.st.slimes);
                            self_sin = w.trig[2 * ci]; self_cos = w.trig[2 * ci + 1];
                        }
                        const int geo_space = (w.flags & BOPL4_STATE_SPACE) != 0;
                        const int geo_grounded = (controller != NULL) && controller->state != 2 && controller->state != 8 && controller->state != 10;
                        const int geo_in_ab = (controller != NULL) && ((controller->flags & BOPL_SLIME_IN_ABILITY) != 0);
                        const int geo_suppress = (controller != NULL) && ((controller->flags & BOPL_SLIME_SUPPRESS_INPUT) != 0);
                        const int geo_alive = (controller != NULL) && self->alive_bodies > 0;
                        bopl4_scene_set_geo(w.scene, (float)bopl_fix(self->scale), (float)bopl_fix(w.st.header.player_time_scale),
                                            self_sin, self_cos, w.delay_ticks, geo_space, geo_grounded, geo_in_ab, geo_suppress, geo_alive);
                    }
                } else {
                    // The slots of the slimes not hidden (or forced: a controlling body), in index order
                    // (slime * 3 + slot) at their prefix by ballots, then each at its rank among them.
                    const BoplRlSlime* slime = &w.st.slimes[i];
                    const unsigned bits = i < S && (!seen.hidden || slime == controller || slime == enemy_controller) ? (unsigned)seen.slots : 0u;
                    const unsigned below = (1u << lane) - 1u;
                    int at = 0, n = 0;
                    #pragma unroll
                    for (int q = 0; q < 3; q++) {
                        const unsigned b = __ballot_sync(0xffffffffu, bits >> q & 1u);
                        at += __popc(b & below); n += __popc(b);
                    }
                    #pragma unroll
                    for (int q = 0; q < 3; q++) {
                        if (!(bits >> q & 1u)) continue;
                        double priority = seen.priority[q];
                        if (slime == controller) priority -= 1.0e12; else if (slime == enemy_controller) priority -= 1.0e11;
                        sh.slot_key[lr][at] = br4e_key(priority); sh.slot_index[lr][at] = (unsigned short)(i * 3 + q);
                        at++;
                    }
                    __syncwarp();
                    for (int c = lane; c < n; c += 32) {
                        const unsigned long long key = sh.slot_key[lr][c];
                        int rank = 0;
                        for (int d = 0; d < n; d++) { const unsigned long long o = sh.slot_key[lr][d]; rank += o < key || (o == key && d < c); }
                        if (rank < BOPL4_SLOTS) w.slots[rank] = sh.slot_index[lr][c];
                    }
                    __syncwarp();
                    if (lane == 0) {
                        w.slot_count = n < BOPL4_SLOTS ? n : BOPL4_SLOTS;
                        // The counts' rest; the nearest if a distance is NaN.
                        w.c.count = min(w.c.active_count, (int)BOPL4_ENTITIES);
                        if (w.time_stop < BOPL4_STATE_ENTITIES) { w.c.time_stop_known = 1; w.c.time_stop_remaining = w.st.entities[w.time_stop].reserved[1]; }
                        if (w.nan) {
                            double distances[BOPL4_ENTITIES];
                            int count = 0;
                            for (int k = 0; k < w.E; k++) if (w.kept[k]) bopl_nearest(w.nearest, distances, &count, BOPL4_ENTITIES, (uint32_t)k, w.distance[k]);
                        }
                    }
                }
            }
        } else {
            // The nearest: every kept entity at its rank by (distance, index), from the keys (an entity not kept
            // ranks after every kept one).
            const int at0 = BR4E_ROWS, i0 = sh.off[at0];   // the entity pass's items
            for (int i = u - 64; i < sh.off[2 * BR4E_ROWS] - i0; i += BR4E_REST - 64) {
                int at = at0;
                while (sh.off[at + 1] <= i + i0) at++;
                const int k = i + i0 - sh.off[at];
                Br4ERow& w = sh.row[at - at0];
                if (k >= sh.cnt[at] || w.nan || !w.kept[k]) continue;
                const unsigned long long d = w.dkey[k];
                int rank = 0;
                #pragma unroll 4
                for (int j = 0; j < w.E; j++) { const unsigned long long e = w.dkey[j]; rank += e < d || (e == d && j < k); }
                if (rank < BOPL4_ENTITIES) w.nearest[rank] = (uint32_t)k;   // past BOPL4_ENTITIES the row keeps none
            }
        }
    }
    __syncthreads();

    // P3: a warp per row the circles, a warp per row the walls and water.
    if (warp < BR4E_ROWS && sh.valid[warp]) {
        Br4ERow& w = sh.row[warp];
        Bopl4Scene* s = w.scene;
        const int count = w.c.count, total = count + w.slime_count;
        int base = 0;
        for (int i0 = 0; i0 < total; i0 += 32) {
            const int i = i0 + lane;
            const float* c = nullptr; int32_t cls = 0; int has = 0;
            if (i < count) { const uint32_t k = w.nearest[i]; has = w.ehas[k]; c = w.ecirc[k]; cls = w.ecls[k]; }
            else if (i < total) { const uint32_t k = w.nearby[i - count]; has = w.shas[k]; c = w.scirc[k]; cls = w.scls[k]; }
            const unsigned ballot = __ballot_sync(0xffffffffu, has);
            if (has) bopl4_scene_circle(s, base + __popc(ballot & ((1u << lane) - 1u)), c, cls);
            base += __popc(ballot);
        }
        if (lane == 0) s->circle_count = base;
    } else if (warp >= BR4E_ROWS && warp < 2 * BR4E_ROWS && sh.valid[warp - BR4E_ROWS]) {
        // bopl4_scene_fill's walls: the first BOPL4F_WALLS candidates in entity order.
        const Br4ERow& w = sh.row[warp - BR4E_ROWS];
        Bopl4Scene* s = w.scene;
        int na = 0, nr = 0;
        unsigned long long axis_lethal = 0, rot_lethal = 0, rot_skew = 0;
        for (int k0 = 0; k0 < w.E; k0 += 32) {
            const int k = k0 + lane, kind = k < w.E ? w.kind[k] : BOPL4_SCENE_NONE;
            const unsigned below = (1u << lane) - 1u;
            const unsigned axis = __ballot_sync(0xffffffffu, kind == BOPL4_SCENE_AXIS), rot = __ballot_sync(0xffffffffu, kind == BOPL4_SCENE_ROT);
            const int ia = na + __popc(axis & below), ir = nr + __popc(rot & below);
            if ((kind == BOPL4_SCENE_AXIS || kind == BOPL4_SCENE_ROT) && ia + ir < BOPL4F_WALLS) {
                // The masks by the warp's OR below (bopl4_scene_axis and _rot OR them in).
                if (kind == BOPL4_SCENE_AXIS) { bopl4_scene_axis(s, ia, w.wall[k], 0); if (w.lethal[k]) axis_lethal |= 1ull << ia; }
                else {
                    bopl4_scene_rot(s, ir, w.wall[k], 0, 0);
                    if (w.lethal[k]) rot_lethal |= 1ull << ir;
                    if (w.skew[k]) rot_skew |= 1ull << ir;
                }
            }
            // Past the cap no candidate is kept: the counts stop there (the walls are taken in entity order).
            const unsigned kept = __ballot_sync(0xffffffffu, (kind == BOPL4_SCENE_AXIS || kind == BOPL4_SCENE_ROT) && ia + ir < BOPL4F_WALLS);
            na += __popc(kept & axis); nr += __popc(kept & rot);
        }
        axis_lethal = br4e_or(axis_lethal); rot_lethal = br4e_or(rot_lethal); rot_skew = br4e_or(rot_skew);
        // The water's top, a lane an entity: bopl4_scene_fill's scan keeps the first water entity's top and
        // takes a later one only when greater, so it ends at the greatest top, the first in entity order at
        // that value. A top is never NaN (fixed-point sums), so its integer key orders it (key 0, a NaN's, is
        // none): the least index at the greatest key. One lane's pass over the entities was ~3.5k cycles.
        unsigned long long wkey = 0;
        int wk = 0x7fffffff;
        for (int k = lane; k < w.E; k += 32)
            if (w.kind[k] == BOPL4_SCENE_WATER) { const unsigned long long key = br4e_key(w.top[k]); if (key > wkey) { wkey = key; wk = k; } }
        unsigned long long most = wkey;
        #pragma unroll
        for (int o = 16; o; o >>= 1) { const unsigned long long v = __shfl_xor_sync(0xffffffffu, most, o); most = v > most ? v : most; }
        int first = wkey == most ? wk : 0x7fffffff;
        #pragma unroll
        for (int o = 16; o; o >>= 1) first = min(first, __shfl_xor_sync(0xffffffffu, first, o));
        if (lane == 0) {
            s->axis_count = na; s->rot_count = nr;
            s->axis_lethal = axis_lethal; s->rot_lethal = rot_lethal; s->rot_skew = rot_skew;
            if (most) { s->flags |= BOPL4F_WATER; s->water_top = (float)w.top[first]; } else s->water_top = -1e9f;
        }
    }
    // The unused set slots zeroed.
    for (int lr = 0; lr < BR4E_ROWS; lr++) {
        if (!sh.valid[lr]) continue;
        const Br4ERow& w = sh.row[lr];
        const int sets[4][3] = {{BOPL4_OBS_PLAYER_OFFSET, BOPL4_PLAYER_FEATURES * w.P, BOPL4_PLAYER_FEATURES * BOPL4_PLAYERS},
                                {BOPL4_OBS_SLOT_OFFSET, BOPL4_SLOT_FEATURES * w.slot_count, BOPL4_SLOT_FEATURES * BOPL4_SLOTS},
                                {BOPL4_OBS_ENTITY_OFFSET, BOPL4_ENTITY_FEATURES * w.c.count, BOPL4_ENTITY_FEATURES * BOPL4_ENTITIES},
                                {BOPL4_OBS_SLIME_OFFSET, BOPL4_SLIME_FEATURES * w.slime_count, BOPL4_SLIME_FEATURES * BOPL4_SLIMES}};
        for (int q = 0; q < 4; q++) for (int i = sets[q][1] + t; i < sets[q][2]; i += BR4E_THREADS) w.out[sets[q][0] + i] = 0.0f;
    }
    // The row's items' counts and what they read, for br4_items.
    if (t < BR4E_ROWS && r0 + t < rows) {
        const int lr = t;
        Br4ERow& w = sh.row[lr];
        const int valid = sh.valid[lr];
        const int n[BR4E_SEGS] = {valid ? w.c.count : 0, valid ? w.slime_count : 0, valid ? w.slot_count : 0, valid ? w.P : 0,
                                  valid, valid, valid};
        for (int q = 0; q < BR4E_SEGS; q++) counts[(r0 + lr) * 8 + q] = n[q];
        if (valid && w.enemy.player) w.enemy.player = &metas[r0 + lr].st.players[w.enemy.player - w.st.players];
    }
    __syncthreads();
    br4r_pdl_release();
    constexpr int MW = (int)(sizeof(Br4Meta) / 4);
    for (int i = t; i < BR4E_ROWS * MW; i += BR4E_THREADS) {
        const int lr = i / MW, j = i % MW;
        if (sh.valid[lr]) ((int32_t*)&metas[r0 + lr])[j] = ((const int32_t*)static_cast<const Br4Meta*>(&sh.row[lr]))[j];
    }
}

// ---- The row items (pack mode 4): br4_items ----
// Per (row, item, part) over every row of the launch, one kind after
// another, a kind from a warp's first thread (a warp runs one function): the
// entity, slime, slot and player rows, then the self, opponent and global
// blocks, each row or block cut into the parts its writer function names
// (bopl4_entity_part ...): a thread runs its part as one dependent chain at
// FP64 latency, so the parts run side by side.
// `blocks` blocks of bopl4_rays_items beside the rays' (independent work:
// the two overlap), the items dealt out a warp at a time round the blocks so
// the entity rows spread over the SMs. Each block scans the counts
// bopl4_encode_rows left (BR4R_MAX_ROWS rows at most per launch).
constexpr int BR4R_BLOCKS = 64, BR4R_MAX_ROWS = 512;
// The kinds: (count, part) per segment, a count of BR4E_SEGS (per row) each.
constexpr int BR4R_KINDS = BOPL4_ENTITY_PARTS + BOPL4_SLIME_PARTS + 1 + BOPL4_PLAYER_PARTS + 2 + BOPL4_OPPONENT_PARTS + 1;
__constant__ unsigned char br4r_count[BR4R_KINDS] = {0, 0, 0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5, 5, 6};
__constant__ unsigned char br4r_part[BR4R_KINDS] = {0, 1, 2, 3, 0, 1, 0, 0, 1, 0, 1, 0, 1, 2, 0};
static_assert(BR4R_KINDS == 15, "the tables above");
__host__ __device__ constexpr int br4r_seg(int k) { return k < 4 ? 0 : k < 6 ? 1 : k < 7 ? 2 : k < 9 ? 3 : k < 11 ? 4 : k < 14 ? 5 : 6; }   // br4r_count
struct Br4IShared { int pre[BR4E_SEGS][BR4R_MAX_ROWS + 1], base[BR4R_KINDS + 1]; int4 wsum[BR4_RAYS_THREADS / 32][2]; };
// Columns [LO, HI) of an item's row from the thread's copy to dst, A the
// floats dst is aligned to (16 bytes: 4): each store as wide as the
// alignment allows. A writer function's scattered float stores to the row
// (one sector a lane, the parts' rows lying apart) clogged the SM's L1 for
// every warp on it, the rays' shared loads too.
template <int LO, int HI, int A>
__device__ __forceinline__ void br4_put(float* __restrict__ dst, const float* row) {
    #pragma unroll
    for (int i = LO; i < HI;) {
        if (A == 4 && i % 4 == 0 && i + 4 <= HI) { *(float4*)(dst + i) = *(const float4*)(row + i); i += 4; }
        else if (i % 2 == 0 && i + 2 <= HI) { *(float2*)(dst + i) = *(const float2*)(row + i); i += 2; }
        else { dst[i] = row[i]; i += 1; }
    }
}
static_assert(BOPL_OBS_STRIDE % 4 == 0 && BOPL4_OBS_ENTITY_OFFSET % 4 == 0 && BOPL4_ENTITY_FEATURES % 4 == 0 && BOPL4_OBS_PLAYER_OFFSET % 4 == 0 &&
              BOPL4_PLAYER_FEATURES % 4 == 0 && BOPL4_OBS_GLOBAL_OFFSET % 4 == 0, "the 16-byte rows");
static_assert(BOPL4_OBS_SLIME_OFFSET % 2 == 0 && BOPL4_SLIME_FEATURES % 2 == 0 && BOPL4_OBS_SLOT_OFFSET % 2 == 0 && BOPL4_SLOT_FEATURES % 2 == 0 &&
              BOPL4_OBS_SELF_OFFSET % 2 == 0 && BOPL4_OBS_OPPONENT_OFFSET % 2 == 0, "the 8-byte rows");
static_assert(BOPL4_ENTITY_FEATURES == 48 && BOPL4_SLIME_FEATURES == 42 && BOPL4_SLOT_FEATURES == 18 && BOPL4_PLAYER_FEATURES == 32 &&
              BOPL_PLAYER_FEATURES == 20 && BOPL4_SELF == 44 && BOPL4_OPPONENT == 56 && BOPL4_GLOBAL == 66, "the parts' columns below");
__device__ static void br4_items(const Br4Meta* __restrict__ metas, const int* __restrict__ counts, int rows, int block, int blocks,
                                 Br4IShared& sh) {
    constexpr int T = BR4_RAYS_THREADS, W = T / 32;
    static_assert(BR4R_MAX_ROWS <= 2 * T && BR4E_SEGS <= 8, "up to two threads per row, its counts two int4s");
    const int t = threadIdx.x, lane = t & 31, wid = t >> 5;
    int carry[BR4E_SEGS];
    #pragma unroll
    for (int q = 0; q < BR4E_SEGS; q++) carry[q] = 0;
    for (int base_r = 0; base_r < rows; base_r += T) {
        const int r = base_r + t;
        int c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (r < rows) {
            const int4 a = ((const int4*)counts)[2 * r], b = ((const int4*)counts)[2 * r + 1];
            c[0] = a.x; c[1] = a.y; c[2] = a.z; c[3] = a.w; c[4] = b.x; c[5] = b.y; c[6] = b.z; c[7] = b.w;
        }
        int x[BR4E_SEGS];
        #pragma unroll
        for (int q = 0; q < BR4E_SEGS; q++) x[q] = c[q];
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1)
            #pragma unroll
            for (int q = 0; q < BR4E_SEGS; q++) { const int y = __shfl_up_sync(0xffffffffu, x[q], o); if (lane >= o) x[q] += y; }
        if (lane == 31) { sh.wsum[wid][0] = make_int4(x[0], x[1], x[2], x[3]); sh.wsum[wid][1] = make_int4(x[4], x[5], x[6], 0); }
        __syncthreads();
        int below[BR4E_SEGS], chunk_tot[BR4E_SEGS];
        #pragma unroll
        for (int q = 0; q < BR4E_SEGS; q++) below[q] = chunk_tot[q] = 0;
        #pragma unroll
        for (int v = 0; v < W; v++) {
            const int4 a = sh.wsum[v][0], b = sh.wsum[v][1];
            const int y[BR4E_SEGS] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z};
            #pragma unroll
            for (int q = 0; q < BR4E_SEGS; q++) { chunk_tot[q] += y[q]; below[q] += v < wid ? y[q] : 0; }
        }
        #pragma unroll
        for (int q = 0; q < BR4E_SEGS; q++) if (r < rows) sh.pre[q][r] = carry[q] + below[q] + x[q] - c[q];
        #pragma unroll
        for (int q = 0; q < BR4E_SEGS; q++) carry[q] += chunk_tot[q];
        if (base_r + T < rows) __syncthreads();
    }
    if (t == 0) {
        int base = 0;
        sh.base[0] = 0;
        #pragma unroll
        for (int q = 0; q < BR4E_SEGS; q++) sh.pre[q][rows] = carry[q];
        #pragma unroll
        for (int k = 0; k < BR4R_KINDS; k++) sh.base[k + 1] = base = (base + carry[br4r_seg(k)] + 31) & ~31;
    }
    __syncthreads();
    const int end = sh.base[BR4R_KINDS];
    for (int it = 0; ((block + blocks * (wid + W * it)) << 5) < end; it++) {
        const int i = ((block + blocks * (wid + W * it)) << 5) + lane;
        if (i >= end) continue;
        int kind = 0;
        #pragma unroll
        for (int k = 1; k < BR4R_KINDS; k++) kind += sh.base[k] <= i;
        const int q = br4r_count[kind], part = br4r_part[kind];
        const int j = i - sh.base[kind];
        if (j >= sh.pre[q][rows]) continue;   // the padding to the next kind's warp
        int rl = 0, rh = rows;                 // the last row whose items start at or before j
        while (rh - rl > 1) { const int m = (rl + rh) >> 1; if (sh.pre[q][m] <= j) rl = m; else rh = m; }
        const int k = j - sh.pre[q][rl];
        const Br4Meta& w = metas[rl];
        const BoplRlState* state = &w.st;
        const BoplRlPlayer* self = &state->players[w.a];
        const BoplRlEntity* entities = state->entities;
        const BoplRlSlime* slimes = state->slimes;
        const Bopl4Enemy* enemy = &w.enemy;
        float* out = w.out;
        // The part is written to the thread's row, then its columns to the row in memory.
        alignas(16) float row[BOPL4_GLOBAL];
        if (q == 0) {
            float* dst = out + BOPL4_OBS_ENTITY_OFFSET + (size_t)k * BOPL4_ENTITY_FEATURES;
            bopl4_entity_part(row, part, state, &entities[w.nearest[k]], self, w.x, w.y, w.vx, w.vy, enemy, w.ablation);
            if (part == 0) { br4_put<0, 33, 4>(dst, row); br4_put<47, 48, 4>(dst, row); }
            else if (part == 1) br4_put<34, 45, 4>(dst, row);
            else if (part == 2) br4_put<33, 34, 4>(dst, row);
            else br4_put<45, 47, 4>(dst, row);
        } else if (q == 1) {
            float* dst = out + BOPL4_OBS_SLIME_OFFSET + (size_t)k * BOPL4_SLIME_FEATURES;
            const uint32_t j = w.nearby[k];
            const BoplRlSlime* slime = &slimes[j];
            bopl4_slime_part(row, part, state, slime, self, w.x, w.y, w.vx, w.vy, enemy, slime == w.controller || slime == w.enemy_controller,
                             w.trig[2 * j], w.trig[2 * j + 1], w.ablation);
            if (part == 0) br4_put<0, 30, 2>(dst, row);
            else br4_put<30, 42, 2>(dst, row);
        } else if (q == 2) {
            bopl4_slot_row(row, state, &slimes[w.slots[k] / 3], w.slots[k] % 3, self, w.x, w.y, enemy);
            br4_put<0, BOPL4_SLOT_FEATURES, 2>(out + BOPL4_OBS_SLOT_OFFSET + (size_t)k * BOPL4_SLOT_FEATURES, row);
        } else if (q == 3) {
            float* dst = out + BOPL4_OBS_PLAYER_OFFSET + (size_t)k * BOPL4_PLAYER_FEATURES;
            const uint32_t index = k == 0 ? (uint32_t)w.a : ((uint32_t)k <= (uint32_t)w.a ? (uint32_t)k - 1 : (uint32_t)k);
            bopl4_player_part(row, part, state, &state->players[index], self, w.x, w.y, w.vx, w.vy, w.ablation);
            if (part == 0) br4_put<0, 20, 4>(dst, row);
            else br4_put<20, 32, 4>(dst, row);
        } else if (q == 4) {
            float* dst = out + BOPL4_OBS_SELF_OFFSET;
            const int c = w.controller ? (int)(w.controller - slimes) : -1;
            if (part == 0) { bopl_player_features(row, state, self, self, w.x, w.y); br4_put<0, 20, 2>(dst, row); }
            else {
                bopl4_body(row + BOPL_PLAYER_FEATURES, w.controller, c < 0 ? 0.0f : w.trig[2 * c], c < 0 ? 0.0f : w.trig[2 * c + 1]);
                br4_put<20, 44, 2>(dst, row);
            }
        } else if (q == 5) {
            float* dst = out + BOPL4_OBS_OPPONENT_OFFSET;
            const int c = enemy->slime ? (int)(enemy->slime - slimes) : -1;
            bopl4_opponent_part(row, part, state, enemy, self, w.x, w.y, w.vx, w.vy,
                                c < 0 ? 0.0f : w.trig[2 * c], c < 0 ? 0.0f : w.trig[2 * c + 1], w.ablation);
            if (part == 0) {
                br4_put<0, 20, 2>(dst, row);
                if (w.flags & BOPL4_STATE_ENEMY) {
                    out[BOPL4_OBS_PRIVILEGED_OFFSET + 43] = bopl4_stale_enemy(w.enemy_dx, row[9]);
                    out[BOPL4_OBS_PRIVILEGED_OFFSET + 44] = bopl4_stale_enemy(w.enemy_dy, row[10]);
                }
            } else if (part == 1) br4_put<20, 44, 2>(dst, row);
            else br4_put<44, 56, 2>(dst, row);
        } else {
            bopl4_global_block(row, state, &w.c, (uint32_t)w.max_ticks, (w.flags & BOPL4_STATE_SPACE) != 0, w.controller, 0, 1);
            br4_put<0, BOPL4_GLOBAL, 4>(out + BOPL4_OBS_GLOBAL_OFFSET, row);
        }
    }
}

// The scene bopl4_encode_rows left in global memory, by the whole block:
// the whole struct in one pass, every load in flight at once (the unused
// capacity comes along and is never read). Copying the used parts sized by
// the counts took five dependent memory rounds, ~6 us of a ~24 us ray block.
__device__ static void br4_scene_fetch(const Bopl4Scene* __restrict__ g, Br4Shared& sh) {
    constexpr int W = (int)(sizeof(Bopl4Scene) / 8), T = BR4_RAYS_THREADS, NL = (W + T - 1) / T;
    static_assert(sizeof(Bopl4Scene) % 8 == 0, "copied by 8-byte words");
    const uint2* src = (const uint2*)g;
    uint2* dst = (uint2*)&sh.s;
    uint2 v[NL];
    #pragma unroll
    for (int t = 0; t < NL; t++) if (t * T + (int)threadIdx.x < W) v[t] = src[t * T + threadIdx.x];
    #pragma unroll
    for (int t = 0; t < NL; t++) if (t * T + (int)threadIdx.x < W) dst[t * T + threadIdx.x] = v[t];
    __syncthreads();
}

// bopl4f_surfaces with the circles split across the ray's lanes; every lane
// gets the result.
__device__ static float br4_surfaces(const Br4Shared& sh, int lane, float dx, float dy, int* cls, float* closing) {
    const Bopl4Scene* s = &sh.s;
    const float x = s->x, y = s->y;
    float best = (float)BOPL4_RAY_LENGTH;
    *cls = -1; *closing = 0.0f;
    if ((s->flags & BOPL4F_WATER) && dy < -1e-9f) { float d = bopl4f_div(s->water_top - y, dy); if (d >= 0.0f && d < best) { best = d; *cls = 2; } }
    if (dy > 1e-9f) { float d = bopl4f_div(BOPL4F_BLAST_Y - y, dy); if (d >= 0.0f && d < best) { best = d; *cls = 2; } }
    if (dx > 1e-9f) { float d = bopl4f_div(BOPL4F_BLAST_X - x, dx); if (d >= 0.0f && d < best) { best = d; *cls = 2; } }
    if (dx < -1e-9f) { float d = bopl4f_div(-BOPL4F_BLAST_X - x, dx); if (d >= 0.0f && d < best) { best = d; *cls = 2; } }
    // The first circle at the least distance below the planes' best: four circles a lane at once, without
    // branches (a circle the ray misses, or past the count, is dropped by the select).
    float cbest = best;
    int win = -1;
    for (int i0 = lane; i0 < s->circle_count; i0 += 4 * BR4_LANES) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const int i = i0 + k * BR4_LANES;
            const float4 c = sh.circle[i];
            const float along = c.x * dx + c.y * dy, perp2 = c.z - along * along;
            float d = along - bopl4f_sqrt(c.w - perp2);
            d = d < 0.0f ? 0.0f : d;
            const bool take = i < s->circle_count && !(along < 0.0f) && !(perp2 > c.w) && d < cbest;
            cbest = take ? d : cbest; win = take ? i : win;
        }
    }
    const unsigned m = br4_ray_mask();
    #pragma unroll
    for (int o = 1; o < BR4_LANES; o <<= 1) {
        const float od = __shfl_xor_sync(m, cbest, o);
        const int ow = __shfl_xor_sync(m, win, o);
        if (ow >= 0 && (od < cbest || (od == cbest && (win < 0 || ow < win)))) { cbest = od; win = ow; }
    }
    if (win >= 0) {
        best = cbest; *cls = 3 + s->cclass[win];
        *closing = -((s->cvx[win] - s->svx) * dx + (s->cvy[win] - s->svy) * dy);
    }
    return best;
}

// bopl4f_sdf at (x, y) over the n walls, or over the lethal ones, by one
// thread from the unified walls four at a time (their loads and square roots
// in flight together; bopl4f_sdf's loop over the mask's bits ran them one
// after another): the minimum in any order is the same float (no SDF is -0,
// bopl4f_box, and a NaN is never taken).
__device__ static float br4_sdf(const Br4Shared& sh, int n, bool lethal, float x, float y) {
    const int na = sh.s.axis_count;
    float d = 1e9f;
    for (int j = 0; j < n; j += 4) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const float w = br4_wall_sdf(sh, j + k, x, y);
            const int at = sh.w.index[j + k];
            const bool in = j + k < n && (!lethal || (at < na ? (sh.s.axis_lethal >> at) & 1ull : (sh.s.rot_lethal >> (at - na)) & 1ull));
            d = in && w < d ? w : d;
        }
    }
    return d;
}

// bopl4f_lethal_at across the ray's lanes: the first strict minimum in wall
// order, the least (SDF, index) below 1e9 over the sorted walls.
__device__ static int br4_lethal_at(const Br4Shared& sh, int lane, float x, float y) {
    const int na = sh.s.axis_count, n = na + sh.s.rot_count;
    float best = 1e9f;
    int at = -1;
    for (int j = lane; j < n; j += BR4_LANES) {
        const float d = br4_wall_sdf(sh, j, x, y);
        const int k = sh.w.index[j];
        if (d < best || (d == best && at >= 0 && k < at)) { best = d; at = k; }
    }
    const unsigned m = br4_ray_mask();
    #pragma unroll
    for (int o = 1; o < BR4_LANES; o <<= 1) {
        const float od = __shfl_xor_sync(m, best, o);
        const int oa = __shfl_xor_sync(m, at, o);
        if (oa >= 0 && (od < best || (od == best && (at < 0 || oa < at)))) { best = od; at = oa; }
    }
    if (at < 0) return 0;
    return at < na ? (int)((sh.s.axis_lethal >> at) & 1ull) : (int)((sh.s.rot_lethal >> (at - na)) & 1ull);
}

// bopl4f_finish by the ray's lanes, lane 0 writing.
__device__ static void br4_finish(const Br4Shared& sh, int lane, float dx, float dy, float best, int cls, float closing, float wall, float* out) {
    const Bopl4Scene* s = &sh.s;
    if (s->axis_count + s->rot_count && wall < (float)BOPL4_RAY_LENGTH && wall <= best) {
        best = wall; cls = br4_lethal_at(sh, lane, s->x + dx * wall, s->y + dy * wall); closing = 0.0f;
    }
    if (lane) return;
    out[0] = bopl4f_div(best, (float)BOPL4_RAY_LENGTH);
    for (int c = 0; c < 6; c++) out[1 + c] = cls == c;
    out[7] = cls >= 3 ? bopl4f_clip(bopl4f_div(closing, (float)BOPL4_VELOCITY_SCALE)) : 0.0f;
}

// bopl4f_march over the first n walls, each step's SDF split across the
// ray's L lanes: K walls a lane unrolled, every load and SDF of a step in
// flight at once (a lane past n computes on a wall it then drops), the rest
// (n > 4 L) in a loop. The whole warp steps until its last live ray ends
// (the lanes ran that long anyway), so the shuffles take the full mask: a
// ray's own mask cost a convergence check per shuffle. A step's SDF at t is
// taken before t's end checks and the warp's exit branch, so the branch
// resolves beside the SDF instead of in front of it (~50 cycles a step; the
// last step's SDF is wasted). The minima are fminf, one instruction:
// w < d ? w : d is the same float, as d is never NaN (fminf drops a NaN w as
// the select does) and neither is -0 (bopl4f_box).
// With exit (bopl4f_march's, layout v4.3) a ray that starts inside the walls
// marches to where it leaves them, its steps -d and at least 0.05.
template <int L, int K>
__device__ static float br4_march(const Br4Shared& sh, int n, int lane, bool live, float ox, float oy, float dx, float dy, float max, float limit,
                                  bool exit) {
    float t = 0.0f, out = 0.0f;
    bool inside = false;
    for (int i = 0; i < 32; i++) {
        const float px = ox + dx * t, py = oy + dy * t;
        float d = 1e9f;
        #pragma unroll
        for (int k = 0; k < K; k++) { const int j = lane + k * L; const float w = br4_wall_sdf(sh, j, px, py); d = j < n ? fminf(w, d) : d; }
        if (K == 4) for (int j = lane + K * L; j < n; j += L) d = fminf(br4_wall_sdf(sh, j, px, py), d);
        #pragma unroll
        for (int o = 1; o < L; o <<= 1) d = fminf(__shfl_xor_sync(0xffffffffu, d, o), d);
        if (live && !(t < max)) { out = max; live = false; }
        if (live && t >= limit) { out = limit; live = false; }
        if (!__any_sync(0xffffffffu, live)) return out;
        if (i == 0) inside = exit && d < 0.0f;
        if (live && (inside ? !(d < 0.0f) : d < 0.05f)) { out = t; live = false; }
        t += inside ? (-d < 0.05f ? 0.05f : -d) : d;
    }
    return live ? max : out;
}

// The walls culled at a cull bound (a group's reach + 0.1): the keys at or
// below it, counted by the calling warp (a ballot per 32).
__device__ __forceinline__ int br4_culled(const Br4Shared& sh, float bound) {
    int n = 0;
    #pragma unroll
    for (int c = 0; c < BR4_WALLS; c += 32) n += __popc(__ballot_sync(0xffffffffu, sh.w.key[c + (threadIdx.x & 31)] <= bound));
    return n;
}
// br4_march with the walls a lane (the same in the whole warp) as its K.
template <int L>
__device__ static float br4_marches(const Br4Shared& sh, int n, int lane, bool live, float ox, float oy, float dx, float dy, float max, float limit,
                                    bool exit = false) {
    switch ((n + L - 1) / L) {
    case 0: case 1: return br4_march<L, 1>(sh, n, lane, live, ox, oy, dx, dy, max, limit, exit);
    case 2: return br4_march<L, 2>(sh, n, lane, live, ox, oy, dx, dy, max, limit, exit);
    case 3: return br4_march<L, 3>(sh, n, lane, live, ox, oy, dx, dy, max, limit, exit);
    default: return br4_march<L, 4>(sh, n, lane, live, ox, oy, dx, dy, max, limit, exit);
    }
}

// bopl4f_march_group: called by all `threads` threads of group g (barrier g,
// whole warps), gt the thread's index in it; an active thread's ray counts
// toward the group's reach, and a live one's (active too) is marched with the
// walls culled at it, by its L lanes. Each warp counts the culled walls
// itself: the same n in every warp, no second barrier. The fan's bound goes
// to sh.fan_cull for warp 7's probes.
template <int L = BR4_LANES>
__device__ static float br4_group(Br4Shared& sh, int g, int threads, int gt, bool active, bool live,
                                  float ox, float oy, float dx, float dy, float max, float limit, bool exit = false) {
    const Bopl4Scene* s = &sh.s;
    if (!(s->axis_count + s->rot_count)) return max;
    const int lane = gt % L;
    if (active && lane == 0) {
        const float r = bopl4f_reach(s, ox, oy, max, limit);
        if (r > 0.0f) atomicMax(&sh.reach[g], __float_as_uint(r));   // reach=r>reach?r:reach from 0
    }
    br4_bar(g, threads);
    const float bound = __uint_as_float(sh.reach[g]) + 0.1f;
    if (g == BR4_FAN && gt == 0) *(volatile unsigned*)&sh.fan_cull = __float_as_uint(bound);
    return br4_marches<L>(sh, br4_culled(sh, bound), lane, live, ox, oy, dx, dy, max, limit, exit);
}

// The aim and line-of-sight casts (bopl4f_aim_rays) by warp 7, into out[2][8].
__device__ static void br4_aim_rays(Br4Shared& sh, int gt, float (*out)[BOPL4_RAY_FEATURES]) {
    const Bopl4Scene* s = &sh.s;
    const int ray = gt / BR4_LANES, lane = gt % BR4_LANES;
    float dx = 0.0f, dy = 0.0f;
    bool active = false;
    if (ray == 0 && (s->flags & BOPL4F_AIMED)) { dx = s->aim_dx; dy = s->aim_dy; active = true; }
    if (ray == 1) active = bopl4f_los(s, &dx, &dy);
    int cls = -1;
    float closing = 0.0f, best = 0.0f;
    if (active) best = br4_surfaces(sh, lane, dx, dy, &cls, &closing);
    const float wall = br4_group(sh, BR4_AIM, 32, gt, active, active, s->x, s->y, dx, dy, (float)BOPL4_RAY_LENGTH, best + 1.0f,
                                 (s->flags & BOPL4F_INSIDE) != 0);
    if (active) br4_finish(sh, lane, dx, dy, best, cls, closing, wall, out[ray]);
}

// Layout v4.4's line to the enemy (bopl4f_line) by warp 7 (gt its lane) into
// its slot: the walls-only cast by the whole warp, a group of one (culled at
// its own reach as bopl4f_march_group culls it), sample k by lane k (br4_sdf
// over every wall is bopl4f_sdf over bopl4f_all: a minimum in any order), a
// ballot, lane 0 writing.
// BR4_LINE_NEG (the negative controls of eval/encode_check.c, never in a
// build that trains): 1 casts without the exit march, 2 samples half a step
// early.
#ifndef BR4_LINE_NEG
#define BR4_LINE_NEG 0
#endif
__device__ static void br4_line(Br4Shared& sh, int gt, float* out) {
    const Bopl4Scene* s = &sh.s;
    float dx = 0.0f, dy = 0.0f, len = 0.0f;
    if (!bopl4f_enemy_line(s, &dx, &dy, &len)) {
        if (gt < BOPL4_RAY_FEATURES) out[gt] = 0.0f;
        return;
    }
    const int walls = s->axis_count + s->rot_count;
    const float max = (float)BOPL4_RAY_LENGTH;
    float t = max;
    if (walls) {
        float reach = 0.0f;
        const float r = bopl4f_reach(s, s->x, s->y, max, max);
        reach = r > reach ? r : reach;
        t = br4_marches<32>(sh, br4_culled(sh, reach + 0.1f), gt, true, s->x, s->y, dx, dy, max, max,
                            BR4_LINE_NEG != 1 && (s->flags & BOPL4F_INSIDE) != 0);
    }
    float x, y;
    bopl4f_line_point(s, dx, dy, len, gt, &x, &y);
#if BR4_LINE_NEG == 2
    { const float tk = len * ((float)gt * 0.03125f); x = s->x + dx * tk; y = s->y + dy * tk; }
#endif
    const unsigned ground = __ballot_sync(0xffffffffu, br4_sdf(sh, walls, false, x, y) < 0.0f);
    if (gt == 0) bopl4f_line_finish(t, len, ground, out);
}

// The terrain block (bopl4f_terrain) by the dash warps (gt their thread),
// given the probes, the dash's landing and warp 7's SDFs: the edge probes,
// ray e side 0's steps 1 .. first_wall[0]-1, then side 1's, then thread 0
// writes the block.
__device__ static void br4_terrain(Br4Shared& sh, int gt, float* out) {
    const Bopl4Scene& s = sh.s;
    const float x = s.x, y = s.y, wt = s.water_top;
    const int walls = s.axis_count + s.rot_count, water = (s.flags & BOPL4F_WATER) != 0;
    float drop = sh.probes[0];
    if (water && y > wt && y - wt < drop) drop = y - wt;
    int first_wall[2] = {9, 9}, first_drop[2] = {9, 9};
    for (int side = 0; side < 2; side++)
        for (int k = 1; k <= 8; k++) if (sh.hit[side * 8 + k - 1]) { first_wall[side] = k; break; }
    const float threshold = drop + 4.0f;
    const bool edges = !(water && y > wt && !(y - wt > threshold)) && walls;
    if (!(water && y > wt && !(y - wt > threshold)) && !walls && 32.0f > threshold) first_drop[0] = first_drop[1] = 1;
    if (edges) {
        const int e = gt / BR4_LANES, left = first_wall[0] - 1, n = left + first_wall[1] - 1;
        const int side = e < left ? 0 : 1, k = side ? e - left + 1 : e + 1;
        const float d = br4_group(sh, BR4_EDGE, BR4_DASH_THREADS, gt, e < n, e < n, x + (side ? 1.5f : -1.5f) * (float)k, y,
                                  0.0f, -1.0f, 32.0f, bopl4f_next_up(threshold));
        if (gt % BR4_LANES == 0) sh.edge_drop[e] = e < n && d > threshold;
        br4_bar(BR4_EDGE, BR4_DASH_THREADS);
    }
    if (gt == 0) {
        if (edges) {
            const int left = first_wall[0] - 1, n = left + first_wall[1] - 1;
            for (int j = 0; j < n; j++) if (sh.edge_drop[j]) {
                const int sj = j < left ? 0 : 1, kj = sj ? j - left + 1 : j + 1;
                if (kj < first_drop[sj]) first_drop[sj] = kj;
            }
        }
        for (int side = 0; side < 2; side++) {
            const int k = first_wall[side] < first_drop[side] ? first_wall[side] : first_drop[side];
            out[2 + side] = bopl4f_div(k <= 8 ? 1.5f * (float)k : (float)BOPL4_DASH_LENGTH, (float)BOPL4_DASH_LENGTH);
            out[4 + side] = first_wall[side] <= 8 && first_wall[side] <= first_drop[side];
        }
        out[0] = bopl4f_div(drop, 32.0f); out[1] = bopl4f_div(sh.probes[1], 32.0f);
        out[6] = water ? bopl4f_clip(bopl4f_div(y - wt, 32.0f)) : 1.0f;
        out[7] = bopl4f_div(sh.lethal, 16.0f);
        out[8] = drop <= 4.0f || sh.dash_landing;
        out[9] = walls ? bopl4f_clip(bopl4f_div(sh.sdf_at[0], 8.0f)) : 1.0f;
        const float h = 0.05f;
        out[10] = walls ? bopl4f_clip(bopl4f_div(sh.sdf_at[1] - sh.sdf_at[2], 2.0f * h)) : 0.0f;
        out[11] = walls ? bopl4f_clip(bopl4f_div(sh.sdf_at[3] - sh.sdf_at[4], 2.0f * h)) : 0.0f;
    }
}

// Parallel block-wide bopl4f_geo_ext (bit-exact with bopl_rays_v4.h):
// Uses sh.w unified walls and sh.raw scratch (dead after br4_scene_prepare).
// Runs the <=9-tick dead-reckoning physics loop with 5 warps computing the 5
// SDF gradient points across 32 lanes each, then runs all 5 cardinal/opponent
// marches + 32 edge wall SDFs + dr_sdf_grad/dr_lethal concurrently across all
// 8 warps, then all 32 edge drop marches concurrently (8 lanes per ray).
template <int FILTER>   // 0 = all, 1 = solid, 2 = lethal
__device__ static float br4_geo_sdf_warp(const Br4Shared& sh, int walls, int na, float x, float y) {
    const int lane = threadIdx.x & 31;
    float d = 1e9f;
    for (int j = lane; j < walls; j += 32) {
        bool keep = true;
        if constexpr (FILTER != 0) {
            const int at = sh.w.index[j];
            const bool lth = at < na ? (((sh.s.axis_lethal >> at) & 1ull) != 0ull)
                                     : (((sh.s.rot_lethal >> (at - na)) & 1ull) != 0ull);
            keep = (FILTER == 2) ? lth : !lth;
        }
        if (keep) d = fminf(br4_wall_sdf(sh, j, x, y), d);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) d = fminf(__shfl_xor_sync(0xffffffffu, d, o), d);
    return d;
}

__device__ static void br4_geo_ext(Br4Shared& sh, const float* __restrict__ prev26, float* __restrict__ out) {
    const Bopl4Scene& s = sh.s;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t meta = s.geo_meta;
    const int n_ticks = (int)(meta & 15u);
    const int is_space = (meta & 16u) != 0;
    int grounded = (meta & 32u) != 0;
    const int in_ab = (meta & 64u) != 0;
    const int suppress = (meta & 128u) != 0;
    const int alive = (meta & 256u) != 0;
    const int na = s.axis_count, nr = s.rot_count, walls = na + nr;
    const int water = (s.flags & BOPL4F_WATER) != 0;
    const float wt = s.water_top;
    const uint64_t all_axis = (1ull << na) - 1ull;
    const uint64_t all_rot = (1ull << nr) - 1ull;
    const bool has_solid = ((all_axis & ~s.axis_lethal) | (all_rot & ~s.rot_lethal)) != 0ull;
    const bool has_lethal = (s.axis_lethal | s.rot_lethal) != 0ull;
    const float rad = 0.76f * (s.geo_scale > 0.0f ? s.geo_scale : 1.0f);
    const float ts = s.geo_ts;
    const float sx = s.x, sy = s.y;
    float px = sx, py = sy, vx = s.svx, vy = s.svy;
    float nx = grounded ? -s.geo_sin : 0.0f, ny = grounded ? s.geo_cos : 1.0f;
    int just_landed = 0;

    // Step A: <=9-tick physics loop (uniform across all 256 threads).
    // Dedicated per-tick scratch sh.raw[st * 8 .. st * 8 + 4] (n_ticks <= 15 -> 120 floats) is race-free with one barrier per tick.
    if (alive && n_ticks > 0 && ts > 0.05f && prev26) {
        const float dt = bopl4f_div(ts, 60.0f);
        int pre_age = n_ticks / 4;
        if (pre_age > 2) pre_age = 2;
        const float* ha0 = pre_age == 0 ? prev26 : (pre_age == 1 ? prev26 + 12 : prev26 + 19);
        int prev_jump = (ha0[3] > 0.5f);
        for (int st = 0; st < n_ticks; st++) {
            int age = (n_ticks - 1 - st) / 4;
            if (age < 0) age = 0;
            if (age > 2) age = 2;
            const float* ha = age == 0 ? prev26 : (age == 1 ? prev26 + 12 : prev26 + 19);
            const float in_x = (ha[0] > 0.5f) ? 0.0f : ha[1];
            const int jump_held = (ha[3] > 0.5f);
            const int jump_edge = jump_held && !prev_jump;
            prev_jump = jump_held;

            bool need_grad = false;
            bool was_grounded_move = false;
            if (grounded && !suppress) {
                if (jump_edge && !in_ab) {
                    const float amt = bopl4f_clamp(0.5f * (ny + 1.0f), 0.25f, 1.0f);
                    const float tx = ny, ty = -nx;
                    const float gs = vx * tx + vy * ty;
                    vx = tx * gs + nx * (0.6f * 45.0f);
                    vy = ty * gs + amt * 45.0f;
                    px += vx * 0.01f; py += vy * 0.01f;
                    grounded = 0;
                } else {
                    const float tx = ny, ty = -nx;
                    float gs = vx * tx + vy * ty;
                    const float target = (!in_ab) ? (in_x * 19.0f) : 0.0f;
                    const float step_dv = 180.0f * dt;
                    float diff = target - gs;
                    if (diff > step_dv) diff = step_dv;
                    else if (diff < -step_dv) diff = -step_dv;
                    gs += diff;
                    vx = tx * gs; vy = ty * gs;
                    px += vx * dt; py += vy * dt;
                    need_grad = true;
                    was_grounded_move = true;
                }
            } else {
                const float g = (is_space ? 0.85f : 1.7f) * ts;
                vy -= g + bopl4f_div(g, 45.0f) * vy;
                if (!suppress && !in_ab) {
                    const float aa = 3.0f * ts;
                    vx += in_x * aa - bopl4f_div(aa, 22.0f) * vx;
                }
                px += vx * dt; py += vy * dt;
                need_grad = true;
            }
            if (need_grad) {
                float sdf_c = 40.0f, cnx = 0.0f, cny = 1.0f;
                if (has_solid) {
                    const int slot = st * 8;
                    if (warp < 5) {
                        const float h = 0.05f;
                        const float qx = warp == 1 ? px + h : (warp == 2 ? px - h : px);
                        const float qy = warp == 3 ? py + h : (warp == 4 ? py - h : py);
                        const float d = br4_geo_sdf_warp<1>(sh, walls, na, qx, qy);
                        if (lane == 0) sh.raw[slot + warp] = d;
                    }
                    __syncthreads();
                    sdf_c = sh.raw[slot + 0];
                    const float gx = sh.raw[slot + 1] - sh.raw[slot + 2];
                    const float gy = sh.raw[slot + 3] - sh.raw[slot + 4];
                    const float len = bopl4f_sqrt(gx * gx + gy * gy);
                    if (len > 1e-5f) { cnx = bopl4f_div(gx, len); cny = bopl4f_div(gy, len); }
                    else { cnx = 0.0f; cny = 1.0f; }
                }
                if (was_grounded_move) {
                    if (sdf_c <= rad + 0.35f) {
                        px += cnx * (rad - sdf_c); py += cny * (rad - sdf_c);
                        nx = cnx; ny = cny;
                    } else grounded = 0;
                } else {
                    if (sdf_c <= rad + 0.05f && (vx * cnx + vy * cny) <= 1.0f) {
                        px += cnx * (rad - sdf_c); py += cny * (rad - sdf_c);
                        nx = cnx; ny = cny;
                        const float tx = ny, ty = -nx;
                        const float gs = vx * tx + vy * ty;
                        vx = tx * gs; vy = ty * gs;
                        grounded = 1; just_landed = 1;
                    }
                }
            }
        }
    }

    // Step B: All 5 cardinal/opponent marches + 32 edge wall SDF checks + dr_sdf_grad & dr_lethal concurrently.
    // Scratch layout in sh.raw (past Step A's max 15 * 8 = 120 floats):
    //   [128..132]: dr_right, dr_up, dr_left, dr_down, opp_down
    //   [133..138]: dr_sdf[0..4], dr_lethal
    //   [144..175] (as int): geo_hit[0..15] (dr), geo_hit[16..31] (opp)
    //   [176..207] (as int): geo_drop[0..15] (dr), geo_drop[16..31] (opp)
    const float cap = (float)BOPL4_RAY_LENGTH;
    const bool has_enemy = (s.flags & BOPL4F_ENEMY) != 0;
    int* geo_hit = (int*)(sh.raw + 144);
    int* geo_drop = (int*)(sh.raw + 176);

    if (warp < 4) {
        const float dx = warp == 0 ? 1.0f : (warp == 2 ? -1.0f : 0.0f);
        const float dy = warp == 1 ? 1.0f : (warp == 3 ? -1.0f : 0.0f);
        const float d = walls ? br4_marches<32>(sh, walls, lane, true, px, py, dx, dy, cap, cap, false) : cap;
        if (lane == 0) sh.raw[128 + warp] = d;
    } else if (warp == 4) {
        float d = cap;
        if (has_enemy && walls) d = br4_marches<32>(sh, walls, lane, true, s.enemy_x, s.enemy_y, 0.0f, -1.0f, cap, cap, false);
        if (lane == 0) sh.raw[132] = d;
    } else if (warp == 5) {
        const bool is_opp = lane >= 16;
        const int idx = is_opp ? (lane - 16) : lane;
        const int side = idx >> 3, k = (idx & 7) + 1;
        const float bx = is_opp ? s.enemy_x : px;
        const float by = is_opp ? s.enemy_y : py;
        const float qx = bx + (side ? 1.5f : -1.5f) * (float)k;
        int hit = 0;
        if (walls && (!is_opp || has_enemy)) hit = (br4_sdf(sh, walls, false, qx, by) < 0.3f) ? 1 : 0;
        geo_hit[lane] = hit;
    } else if (warp == 6) {
        const int grp = lane >> 2, sub = lane & 3;
        const float h = 0.05f;
        const float qx = grp == 1 ? px + h : (grp == 2 ? px - h : px);
        const float qy = grp == 3 ? py + h : (grp == 4 ? py - h : py);
        const bool want_lethal = (grp == 5);
        const bool active = (grp < 5) ? has_solid : (grp == 5 ? has_lethal : false);
        float d = 1e9f;
        if (active) {
            for (int j = sub; j < walls; j += 4) {
                const int at = sh.w.index[j];
                const bool lth = at < na ? (((s.axis_lethal >> at) & 1ull) != 0ull)
                                         : (((s.rot_lethal >> (at - na)) & 1ull) != 0ull);
                if (want_lethal ? lth : !lth) d = fminf(br4_wall_sdf(sh, j, qx, qy), d);
            }
        }
        d = fminf(__shfl_xor_sync(0xffffffffu, d, 1), d);
        d = fminf(__shfl_xor_sync(0xffffffffu, d, 2), d);
        if (grp < 6 && sub == 0) sh.raw[133 + grp] = d;
    }
    __syncthreads();

    // Step C: All 32 edge drop marches concurrently (32 groups of 8 lanes across 256 threads).
    const float dr_down = sh.raw[131];
    float dr_drop = dr_down;
    if (water && py > wt && py - wt < dr_drop) dr_drop = py - wt;
    const float dr_thresh = dr_drop + 4.0f;
    const bool dr_edges = !(water && py > wt && !(py - wt > dr_thresh)) && (walls != 0);
    int dr_fw[2] = {9, 9};
    for (int side = 0; side < 2; side++)
        for (int k = 1; k <= 8; k++) if (geo_hit[side * 8 + k - 1]) { dr_fw[side] = k; break; }

    float opp_drop = sh.raw[132];
    if (has_enemy && water && s.enemy_y > wt && s.enemy_y - wt < opp_drop) opp_drop = s.enemy_y - wt;
    const float opp_thresh = opp_drop + 4.0f;
    const bool opp_edges = has_enemy && !(water && s.enemy_y > wt && !(s.enemy_y - wt > opp_thresh)) && (walls != 0);
    int opp_fw[2] = {9, 9};
    if (has_enemy) {
        for (int side = 0; side < 2; side++)
            for (int k = 1; k <= 8; k++) if (geo_hit[16 + side * 8 + k - 1]) { opp_fw[side] = k; break; }
    }

    if (walls) {
        const int e = tid >> 3, l8 = tid & 7;
        const bool is_opp = e >= 16;
        const int ee = is_opp ? (e - 16) : e;
        const int side = ee >> 3, k = (ee & 7) + 1;
        const bool live = is_opp ? (opp_edges && k < opp_fw[side]) : (dr_edges && k < dr_fw[side]);
        const float ox = (is_opp ? s.enemy_x : px) + (side ? 1.5f : -1.5f) * (float)k;
        const float oy = is_opp ? s.enemy_y : py;
        const float thr = is_opp ? opp_thresh : dr_thresh;
        const float d = br4_marches<8>(sh, walls, l8, live, ox, oy, 0.0f, -1.0f, 32.0f, bopl4f_next_up(thr), false);
        if (l8 == 0) geo_drop[e] = (live && d > thr) ? 1 : 0;
    } else if (tid < 32) {
        geo_drop[tid] = 0;
    }
    __syncthreads();
    br4r_pdl_release();

    // Step D: Write all 24 output features bit-identically to bopl4f_geo_ext.
    if (tid == 0) {
        const float dr_right = sh.raw[128], dr_up = sh.raw[129], dr_left = sh.raw[130];
        auto finish_edge = [&](int base, const int fw[2], bool need_edges, float ey, float thr) -> float2 {
            int fd[2] = {9, 9};
            if (!walls && !(water && ey > wt && !(ey - wt > thr)) && 32.0f > thr) { fd[0] = fd[1] = 1; }
            else if (need_edges) {
                for (int side = 0; side < 2; side++)
                    for (int k = 1; k < fw[side]; k++) if (geo_drop[base + side * 8 + k - 1]) { fd[side] = k; break; }
            }
            float r0, r1;
            { int k = fw[0] < fd[0] ? fw[0] : fd[0]; r0 = bopl4f_div(k <= 8 ? 1.5f * (float)k : (float)BOPL4_DASH_LENGTH, (float)BOPL4_DASH_LENGTH); }
            { int k = fw[1] < fd[1] ? fw[1] : fd[1]; r1 = bopl4f_div(k <= 8 ? 1.5f * (float)k : (float)BOPL4_DASH_LENGTH, (float)BOPL4_DASH_LENGTH); }
            return make_float2(r0, r1);
        };
        const float2 dr_e = finish_edge(0, dr_fw, dr_edges, py, dr_thresh);
        const float dr_water = water ? bopl4f_clip(bopl4f_div(py - wt, 32.0f)) : 1.0f;
        float dr_lethal = 16.0f;
        if (has_lethal) {
            const float d = sh.raw[138];
            if (d < dr_lethal) dr_lethal = d;
        }
        float dr_sdf = 40.0f, dr_nx = 0.0f, dr_ny = 1.0f;
        if (has_solid) {
            dr_sdf = sh.raw[133];
            const float gx = sh.raw[134] - sh.raw[135];
            const float gy = sh.raw[136] - sh.raw[137];
            const float len = bopl4f_sqrt(gx * gx + gy * gy);
            if (len > 1e-5f) { dr_nx = bopl4f_div(gx, len); dr_ny = bopl4f_div(gy, len); }
        }
        out[0] = bopl4f_clamp(bopl4f_div(px - sx, 16.0f), -2.0f, 2.0f);
        out[1] = bopl4f_clamp(bopl4f_div(py - sy, 16.0f), -2.0f, 2.0f);
        out[2] = bopl4f_clamp(vx * 0.025f, -4.0f, 4.0f);
        out[3] = bopl4f_clamp(vy * 0.025f, -4.0f, 4.0f);
        out[4] = (float)grounded;
        out[5] = (float)just_landed;
        out[6] = bopl4f_div(dr_drop, cap);
        out[7] = dr_e.x;
        out[8] = dr_e.y;
        out[9] = dr_water;
        out[10] = bopl4f_div(dr_lethal, 16.0f);
        out[11] = bopl4f_clamp(bopl4f_div(dr_sdf, 16.0f), -2.0f, 2.5f);
        out[12] = dr_nx;
        out[13] = dr_ny;
        out[14] = bopl4f_div(dr_left, cap);
        out[15] = bopl4f_div(dr_right, cap);
        const int has_ground = (dr_down < 25.0f) && (!water || (py - dr_down) > wt + 0.1f);
        out[16] = (float)has_ground;
        out[17] = water ? bopl4f_clamp(1.0f - bopl4f_div(py - wt, 12.0f), 0.0f, 1.0f) : 0.0f;
        out[18] = bopl4f_div(dr_up, cap);
        out[19] = (dr_drop >= 20.0f || dr_lethal < 4.0f) ? 1.0f : 0.0f;
        if (has_enemy) {
            const float2 opp_e = finish_edge(16, opp_fw, opp_edges, s.enemy_y, opp_thresh);
            out[20] = bopl4f_div(opp_drop, cap);
            out[21] = water ? bopl4f_clip(bopl4f_div(s.enemy_y - wt, 32.0f)) : 1.0f;
            out[22] = opp_e.x;
            out[23] = opp_e.y;
        } else {
            out[20] = 0.0f; out[21] = 0.0f; out[22] = 0.0f; out[23] = 0.0f;
        }
    }
}

__device__ static void br4_rays(const float* __restrict__ packed, float* __restrict__ dense, int rows, const Bopl4Scene* __restrict__ scenes,
                                int r, Br4Shared& sh) {
    if (r >= rows) return;
    const float* slot = packed + (long)r * BOPL4_PACK_P;
    const unsigned* hdr = (const unsigned*)slot;
    const unsigned mode = hdr[0];
    if (mode != BOPL4_PACK_MODE_SCENE && mode != BOPL4_PACK_MODE_DENSE_SCENE && mode != BOPL4_PACK_MODE_STATE) return;
    float* region = dense + (long)r * BOPL_OBS_STRIDE + BOPL4_OBS_TERRAIN_OFFSET;
    float* rays = region + BOPL4_TERRAIN;
    float* aim = rays + BOPL4_AIM_RAY * BOPL4_RAY_FEATURES;
    float* los = rays + BOPL4_LOS_RAY * BOPL4_RAY_FEATURES;
    const int i = threadIdx.x;
    if (i < 2 * BOPL4_RAY_FEATURES) sh.aim_out[i / BOPL4_RAY_FEATURES][i % BOPL4_RAY_FEATURES] = 0.0f;
    if (mode == BOPL4_PACK_MODE_STATE) br4_scene_fetch(scenes + r, sh);
    else br4_scene_load(slot, (int)hdr[5], sh);
    br4_scene_prepare(sh);
    const Bopl4Scene& s = sh.s;
    if (!(s.flags & BOPL4F_FAN)) {
        for (int k = i; k < BOPL4_TERRAIN + BOPL4_RAYS * BOPL4_RAY_FEATURES; k += blockDim.x) region[k] = 0.0f;
        if (s.flags & BOPL4F_AIM) {
            if (i >= BR4_MISC) br4_aim_rays(sh, i - BR4_MISC, sh.aim_out);
            __syncthreads();
            if (i < 2 * BOPL4_RAY_FEATURES) (i < BOPL4_RAY_FEATURES ? aim : los)[i % BOPL4_RAY_FEATURES] = sh.aim_out[i / BOPL4_RAY_FEATURES][i % BOPL4_RAY_FEATURES];
        }
        __syncthreads();
        br4_geo_ext(sh, dense + (long)r * BOPL_OBS_STRIDE + BOPL4_OBS_PREVIOUS_OFFSET,
                    dense + (long)r * BOPL_OBS_STRIDE + BOPL4_OBS_GEO_OFFSET);
        return;
    }
    const float x = s.x, y = s.y, wt = s.water_top;
    const int walls = s.axis_count + s.rot_count, water = (s.flags & BOPL4F_WATER) != 0;

    if (i < BR4_FAN_THREADS) {
        // The fan (every other around ray under BOPL4F_HALF), the drop and ceiling probes counting
        // toward its reach. Under BOPL4F_AIM warp 7 writes the aim and line-of-sight slots, so the fan
        // leaves them alone (it wrote them first, then the block's join ordered warp 7's after); under
        // BOPL4F_LINE (never with BOPL4F_AIM) warp 7 writes the line's slot, and the fan's ray there is
        // still cast (it counts toward the fan's reach) but not written.
        const int half = (s.flags & BOPL4F_HALF) != 0, n = half ? BOPL4_RAYS_AROUND / 2 : BOPL4_RAYS;
        const int aimed = (s.flags & BOPL4F_AIM) != 0, lined = !aimed && (s.flags & BOPL4F_LINE);
        if (half) for (int k = i; k < BOPL4_RAYS * BOPL4_RAY_FEATURES; k += BR4_FAN_THREADS) {
            const int ray = k / BOPL4_RAY_FEATURES;
            if ((ray >= BOPL4_RAYS_AROUND || (ray & 1)) && !(aimed && (ray == BOPL4_AIM_RAY || ray == BOPL4_LOS_RAY))
                && !(lined && ray == BOPL4_LINE_RAY)) rays[k] = 0.0f;
        }
        const int ray = i / BR4_LANES, lane = i % BR4_LANES, k = half ? 2 * ray : ray;
        float dx = 0.0f, dy = 0.0f, best = 0.0f, closing = 0.0f, max = 0.0f, limit = 0.0f;
        int cls = -1;
        if (ray < n) {
            dx = br4_dirs.fan[k][0]; dy = br4_dirs.fan[k][1];
            best = br4_surfaces(sh, lane, dx, dy, &cls, &closing);
            limit = best + 1.0f; max = (float)BOPL4_RAY_LENGTH;
        } else if (ray < n + 2) {
            dy = ray == n ? -1.0f : 1.0f; limit = max = 32.0f;
        }
        const float wall = br4_group(sh, BR4_FAN, BR4_FAN_THREADS, i, ray < n + 2, ray < n, x, y, dx, dy, max, limit,
                                     (s.flags & BOPL4F_INSIDE) && ray < n);
        if (ray < n && !(aimed && (k == BOPL4_AIM_RAY || k == BOPL4_LOS_RAY)) && !(lined && k == BOPL4_LINE_RAY))
            br4_finish(sh, lane, dx, dy, best, cls, closing, wall, rays + k * BOPL4_RAY_FEATURES);
    } else if (i < BR4_MISC) {
        // Ground within one dash (bopl4f_terrain), needed when the drop probe is over 4.
        const int gt = i - BR4_FAN_THREADS, ray = gt / BR4_LANES;
        const float dx = br4_dirs.dash[ray][0], dy = br4_dirs.dash[ray][1];
        const float d = br4_group(sh, BR4_DASH, BR4_DASH_THREADS, gt, true, true, x, y, dx, dy, (float)BOPL4_DASH_LENGTH, (float)BOPL4_DASH_LENGTH);
        const float px = x + dx * (d - 0.5f), py = y + dy * (d - 0.5f);
        bool fall = false, wet = false;
        if (!(water && py <= wt)) {
            if (water && !(py - wt > 4.0f)) wet = true;
            else if (walls) fall = true;
        }
        int landing = br4_bar_or(BR4_DASH, BR4_DASH_THREADS, wet);
        if (!landing && br4_bar_or(BR4_DASH, BR4_DASH_THREADS, fall)) {
            const float f = br4_group(sh, BR4_FALL, BR4_DASH_THREADS, gt, fall, fall, px, py, 0.0f, -1.0f, 8.0f, bopl4f_next_up(4.0f));
            landing = br4_bar_or(BR4_DASH, BR4_DASH_THREADS, fall && !(f > 4.0f));
        }
        if (gt == 0) sh.dash_landing = landing;
        br4_bar(BR4_EDGE, BR4_DASH_THREADS + 32);   // warp 7's probes and hits
        br4_terrain(sh, gt, region);
    } else {
        // The single SDFs on one path, a thread each (as three branches the warp ran them one after
        // another): the edge walls' (8-23), the body's and its gradient's (24-28), the lethal distance (29);
        // with no walls (lethal ones) 1e9: no hit, the lethal distance 16, the body's unused.
        const int gt = i - BR4_MISC;
        if (gt >= 8 && gt < 30) {
            float px = x, py = y;
            if (gt < 24) {
                const int e = gt - 8, side = e / 8, k = e % 8 + 1;
                px = x + (side ? 1.5f : -1.5f) * (float)k;
            } else if (gt < 29) {
                const int e = gt - 24;
                const float h = 0.05f;
                px = e == 1 ? x + h : e == 2 ? x - h : x; py = e == 3 ? y + h : e == 4 ? y - h : y;
            }
            const float d = br4_sdf(sh, walls, gt == 29, px, py);
            if (gt < 24) sh.hit[gt - 8] = d < 0.3f;
            else if (gt < 29) sh.sdf_at[gt - 24] = d;
            else sh.lethal = d < 16.0f ? d : 16.0f;
        }
        // The probes ride in the fan's group: its culled walls, once the fan's barrier has its reach
        // (by the time the SDFs are done, as a rule). Without walls they end at their max. Then the dash
        // warps' terrain block may go on, and warp 7 casts the aim and line of sight.
        float probe = 32.0f;
        if (walls) {
            unsigned bound;
            while (!(bound = *(volatile unsigned*)&sh.fan_cull)) {}
            probe = br4_marches<16>(sh, br4_culled(sh, __uint_as_float(bound)), gt % 16, true, x, y, 0.0f, gt < 16 ? -1.0f : 1.0f, 32.0f, 32.0f);
        }
        if (gt % 16 == 0) sh.probes[gt / 16] = probe;
        br4_arrive(BR4_EDGE, BR4_DASH_THREADS + 32);
        if (s.flags & BOPL4F_AIM) br4_aim_rays(sh, gt, sh.aim_out);
        else if (s.flags & BOPL4F_LINE) br4_line(sh, gt, rays + BOPL4_LINE_RAY * BOPL4_RAY_FEATURES);
        __syncwarp();
        if ((s.flags & BOPL4F_AIM) && gt < 2 * BOPL4_RAY_FEATURES)
            (gt < BOPL4_RAY_FEATURES ? aim : los)[gt % BOPL4_RAY_FEATURES] = sh.aim_out[gt / BOPL4_RAY_FEATURES][gt % BOPL4_RAY_FEATURES];
    }
    __syncthreads();
    br4_geo_ext(sh, dense + (long)r * BOPL_OBS_STRIDE + BOPL4_OBS_PREVIOUS_OFFSET,
                dense + (long)r * BOPL_OBS_STRIDE + BOPL4_OBS_GEO_OFFSET);
}

// The row items and the rays in one launch: blocks [0, item_blocks) the
// items (br4_items), the rest a row's rays each.
union Br4FusedShared { Br4Shared rays; Br4IShared items; };
__global__ void __launch_bounds__(BR4_RAYS_THREADS, 4) bopl4_rays_items(const float* __restrict__ packed, float* __restrict__ dense, int rows,
                                                                       const Bopl4Scene* __restrict__ scenes, const Br4Meta* __restrict__ metas,
                                                                       const int* __restrict__ counts, int item_blocks) {
    __shared__ Br4FusedShared sh;
    br4r_pdl_wait();
    if ((int)blockIdx.x < item_blocks) { br4_items(metas, counts, rows, blockIdx.x, item_blocks, sh.items); br4r_pdl_release(); }
    else br4_rays(packed, dense, rows, scenes, blockIdx.x - item_blocks, sh.rays);
}

// The directions, once before any launch (a stream capture cannot copy to a
// symbol), and a scene per slot of the packed buffer `packed` (`slots`
// slots) for the rows encoded from their state: rows of different buffers
// (streams) have their own.
static const float* br4_packed;
static long br4_slots;
static Bopl4Scene* br4_scenes;
static Br4Meta* br4_metas;
static int* br4_counts;
extern "C" void bopl4_rays_init(const float* packed, long slots) {
    Bopl4Dirs dirs;
    bopl4f_dirs_init(&dirs);
    if (cudaMemcpyToSymbol(br4_dirs, &dirs, sizeof(dirs)) != cudaSuccess ||
        cudaMalloc((void**)&br4_scenes, (size_t)slots * sizeof(Bopl4Scene)) != cudaSuccess ||
        cudaMalloc((void**)&br4_metas, (size_t)slots * sizeof(Br4Meta)) != cudaSuccess ||
        cudaMalloc((void**)&br4_counts, (size_t)slots * 8 * sizeof(int)) != cudaSuccess) {
        fprintf(stderr, "bopl4_rays_init failed\n");
        abort();
    }
    br4_packed = packed; br4_slots = slots;
}
// After bopl4_unpack_rows on the same rows: the rows shipped as their state
// (pack mode 4), then the terrain and rays of every row with a scene.
extern "C" void bopl4_rays_launch(const float* packed, float* dense, int rows, cudaStream_t stream) {
    for (int at = 0; at < rows; at += BR4R_MAX_ROWS) {
        const int n = rows - at < BR4R_MAX_ROWS ? rows - at : BR4R_MAX_ROWS;
        const float* p = packed + (long)at * BOPL4_PACK_P;
        float* d = dense + (long)at * BOPL_OBS_STRIDE;
        const long first = (long)(p - br4_packed) / BOPL4_PACK_P;
        if (!br4_scenes || p < br4_packed || first + n > br4_slots) { fprintf(stderr, "bopl4_rays_launch: rows outside the packed buffer\n"); abort(); }
        const int item_blocks = n > 256 ? 128 : BR4R_BLOCKS;
        br4r_launch_pdl(bopl4_encode_rows, dim3((n + BR4E_ROWS - 1) / BR4E_ROWS), dim3(BR4E_THREADS), 0, stream,
                        p, d, n, br4_scenes + first, br4_metas + first, br4_counts + first * 8);
        br4r_launch_pdl(bopl4_rays_items, dim3(item_blocks + n), dim3(BR4_RAYS_THREADS), 0, stream,
                        p, d, n, br4_scenes + first, br4_metas + first, br4_counts + first * 8, item_blocks);
    }
}
