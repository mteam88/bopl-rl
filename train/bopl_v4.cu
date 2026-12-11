/* Policy v4 for the PufferLib CUDA trainer:
 * the observation encoder and the decoder, selected by BOPL_NATIVE_ENCODER=v4
 * (ocean.cu). eval/policy_v4.py is the oracle; train/check_v4.py the
 * parity harness.
 *
 * Encoder (in_dim = BOPL_OBS_STRIDE rows of layout v4, out_dim = hidden):
 *   flat   = ReLU(W_flat obs[:BOPL4_FLAT])                     cuBLAS
 *   rows   = the valid rows of every set, compacted per set across the
 *            minibatch by a deterministic per-sample prefix sum into one
 *            packed bf16 matrix (rows, KPAD); the row count lives on the
 *            device so the launch shape is fixed (CUDA-graph capture); the
 *            GEMMs run over the capacity, or in training over the batch's
 *            row count rounded up to a bucket (enc_prepass: one train graph
 *            per bucket tuple), with the tail kept at zero
 *   h1     = ReLU(W1 x + E[id])   h2 = ReLU(W2 h1)               cuBLAS bf16
 *            (E[id] as the one-hot id block of the packed row against E^T
 *            appended to W1: one GEMM, no gathered addend)
 *   [attention hook: bopl_v4_set_stage, below]
 *   pool   = [max_rows h2, mean_rows h2] per set (empty set -> 0)
 *   out    = LN(W_fusion [flat, pool x 4])                      cuBLAS
 * Decoder (hidden -> [logits..., value] row, stride od1_pad as upstream):
 *   y      = h + W_o ReLU(W_i LN(h))
 *   logits = W_actor y
 *   z      = W_cin LN([y (detached if critic_detach), privileged])
 *   value  = W_v LN(z + W_b2 ReLU(W_b1 LN(z)))          W_cin, W_b1, W_b2: cuBLAS bf16
 * The privileged block comes from the observation rows the encoder gathered
 * (the decoder only receives h): the encoder packs it into a (B, 48) buffer
 * the decoder reads (g_v4_privileged), in the same policy_forward call.
 *
 * Row budget: each set's packed capacity is B x BOPL4_BUDGET_<set> rows
 * (BOPL4_ROW_BUDGET="p,s,e,l" overrides); rows past the capacity are dropped
 * in sample order and counted (bopl_v4_overflow), never silently. Dropping in
 * sample order makes a sample's encoding depend on the samples before it in
 * the minibatch; BOPL4_FULL_ROWS=1 sizes the training capacity for every row
 * (nothing dropped, the rollout's rows) and keeps the budget as the bucket
 * size, so a batch within the budget runs the same shapes bit for bit;
 * BOPL4_FULL_ROWS=p,s,e,l caps the rows each sample keeps per set instead
 * (cut from that sample only, counted), for less memory.
 * Determinism: the GEMMs are cuBLAS with a fixed shape and kernel choice and
 * deterministic split-K reductions; the embedding gradient is dW1's one-hot
 * columns, so it inherits that.
 */
#ifndef BOPL_V4_CU
#define BOPL_V4_CU
#include <cuda.h>
#include <cuda_bf16.h>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include "bopl_layout_v4.h"

namespace v4 {
using bf16 = __nv_bfloat16;

constexpr int STRIDE = BOPL_OBS_STRIDE;
constexpr int FLAT = BOPL4_FLAT;
constexpr int GEO_EXT = BOPL4_GEO_EXT;
constexpr int GEO_OFF = BOPL4_OBS_GEO_OFFSET;
constexpr int PRIV = BOPL4_PRIVILEGED;
constexpr int PRIV_OFF = BOPL4_OBS_PRIVILEGED_OFFSET;
constexpr int BELIEF_DIM = BOPL4_BELIEF_DIM;
constexpr int IDS = BOPL_EMBEDDING_IDS;
constexpr int SETS = 4;
/* A set's packed row is [features | one-hot(id) (IDS, id sets only)] padded
 * to kpad: the embedding add E[id] is the GEMM's product with the one-hot
 * block against [W1 | E^T] (pack_w1), so h1 = ReLU([x | 1_id] [W1 | E^T]^T) =
 * ReLU(W1 x + E[id]) in one GEMM without a gathered addend, and the embedding
 * gradient is dW1's one-hot columns (the same fp32-accumulated GEMM). */
struct Spec { int offset, rows, width, id_col, features, kpad; };
__host__ __device__ constexpr int round16(int x) { return (x + 15) / 16 * 16; }
__host__ __device__ constexpr int kpad_of(int features, int id_col) { return round16(features + (id_col >= 0 ? IDS : 0)); }
#define BOPL4_SPEC_TABLE { \
    {BOPL4_OBS_PLAYER_OFFSET, BOPL4_PLAYERS, BOPL4_PLAYER_FEATURES, -1, BOPL4_PLAYER_FEATURES, kpad_of(BOPL4_PLAYER_FEATURES, -1)}, \
    {BOPL4_OBS_SLOT_OFFSET, BOPL4_SLOTS, BOPL4_SLOT_FEATURES, BOPL4_SLOT_ABILITY_ID, BOPL4_SLOT_FEATURES - 1, kpad_of(BOPL4_SLOT_FEATURES - 1, BOPL4_SLOT_ABILITY_ID)}, \
    {BOPL4_OBS_ENTITY_OFFSET, BOPL4_ENTITIES, BOPL4_ENTITY_FEATURES, BOPL4_ENTITY_ABILITY_ID, BOPL4_ENTITY_FEATURES - 1, kpad_of(BOPL4_ENTITY_FEATURES - 1, BOPL4_ENTITY_ABILITY_ID)}, \
    {BOPL4_OBS_SLIME_OFFSET, BOPL4_SLIMES, BOPL4_SLIME_FEATURES, -1, BOPL4_SLIME_FEATURES, kpad_of(BOPL4_SLIME_FEATURES, -1)}, \
}
constexpr Spec SPEC[SETS] = BOPL4_SPEC_TABLE;
__constant__ Spec c_spec[SETS] = BOPL4_SPEC_TABLE;
constexpr int MAX_KPAD = 96;
static_assert(SPEC[0].kpad <= MAX_KPAD && SPEC[1].kpad <= MAX_KPAD && SPEC[2].kpad <= MAX_KPAD && SPEC[3].kpad <= MAX_KPAD, "kpad");
constexpr int DEFAULT_BUDGET[SETS] = {6, 12, 20, 8};   /* average valid rows per sample the packed buffers hold */
constexpr int TILE = 64;                               /* packed capacities are rounded up to this many rows */
constexpr float LN_EPS = 1e-5f;

/* The shape variables train.py exports (BOPL4_SET_DIM, ...) and the memory log. */
static int env_int(const char* name, int fallback) {
    const char* v = std::getenv(name);
    return v && *v ? std::atoi(v) : fallback;
}

/* Stage timing for the harness (check_v4.cu): when enabled, an event per
 * mark() on the stream; never under graph capture. */
struct Prof { bool on = false; int n = 0; const char* name[64]; cudaEvent_t ev[64]; };
static Prof g_prof;
static void prof_mark(const char* name, cudaStream_t stream) {
    if (!g_prof.on || g_prof.n >= 64) return;
    if (!g_prof.ev[g_prof.n]) cudaEventCreate(&g_prof.ev[g_prof.n]);
    g_prof.name[g_prof.n] = name; cudaEventRecord(g_prof.ev[g_prof.n], stream); g_prof.n++;
}

struct Gather { const float* obs; const int* idx; int T, B_total; };
__device__ __forceinline__ const float* row_ptr(const float* input, const Gather& g, int row) {
    if (g.obs == nullptr) return input + (long)row * STRIDE;
    int segment = row / g.T, tick = row - segment * g.T;
    return g.obs + ((long)tick * g.B_total + g.idx[segment]) * STRIDE;
}
__device__ __forceinline__ int embedding_id(float value) {
    int id = (int)value;
    return id >= 0 && id < IDS && value == (float)id ? id : 0;
}
__device__ __forceinline__ float bf(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bf16 tobf(float v) { return __float2bfloat16(v); }

/* ---- packing ---------------------------------------------------------- */
__device__ __forceinline__ int int4_at(int4 v, int s) { return s == 0 ? v.x : s == 1 ? v.y : s == 2 ? v.z : v.w; }
/* Valid rows (column 0 != 0) of each set per sample. (A warp-per-sample form
 * with ballots measured +0.2%, inside the noise.) */
__global__ void count_rows(const float* input, Gather g, int B, int* counts /* (SETS, B) */) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * SETS) return;
    int s = i / B, b = i - s * B;
    const float* row = row_ptr(input, g, b);
    const Spec sp = c_spec[s];
    int n = 0;
    for (int r = 0; r < sp.rows; r++) n += row[sp.offset + r * sp.width] != 0.0f;
    counts[i] = n;
}
/* Exclusive scan of one set's counts (one block per set, fixed order), the
 * total clamped to the capacity and the overflow past the nominal budget
 * (the capacity itself unless BOPL4_FULL_ROWS, where nothing is dropped).
 * A sample's count above keep[s] (only under BOPL4_FULL_ROWS caps) is cut to
 * its first keep[s] rows in place and the cut rows counted in overflow[SETS + s]. */
__global__ void scan_rows(int* counts, int B, int4 caps, int4 nominal, int4 keep, int* offsets, int* totals, int* overflow) {
    __shared__ int sums[1024];
    __shared__ int carry, cut;
    int s = blockIdx.x, k = int4_at(keep, s);
    int* c = counts + (long)s * B; int* o = offsets + (long)s * B;
    if (threadIdx.x == 0) { carry = 0; cut = 0; }
    __syncthreads();
    for (int base = 0; base < B; base += blockDim.x) {
        int i = base + threadIdx.x;
        int v = i < B ? c[i] : 0;
        if (v > k) { atomicAdd(&cut, v - k); v = k; c[i] = k; }
        sums[threadIdx.x] = v;
        __syncthreads();
        for (int stride = 1; stride < blockDim.x; stride <<= 1) {   /* Hillis-Steele inclusive scan */
            int add = threadIdx.x >= stride ? sums[threadIdx.x - stride] : 0;
            __syncthreads();
            sums[threadIdx.x] += add;
            __syncthreads();
        }
        if (i < B) o[i] = carry + sums[threadIdx.x] - v;
        __syncthreads();
        if (threadIdx.x == 0) carry += sums[blockDim.x - 1];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        int cap = int4_at(caps, s), budget = int4_at(nominal, s);
        totals[s] = carry < cap ? carry : cap;
        overflow[s] = carry > budget ? carry - budget : 0;
        overflow[SETS + s] = cut;
    }
}
/* Scatter set S's valid rows into the packed bf16 matrix ([features |
 * one-hot id] in KPAD columns, zero padded), with their embedding id and
 * sample index: one warp per sample, the valid mask by ballot, rows copied by
 * the warp in row order (the thread-per-row form recomputed each row's rank
 * with an O(rows) strided walk). */
template<int S>
__global__ void scatter_rows(const float* input, Gather g, int B, const int* offsets, const int* counts, int cap,
                             bf16* packed, int* ids, int* sample) {
    const Spec sp = c_spec[S];
    int b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (b >= B) return;
    const float* row = row_ptr(input, g, b) + sp.offset;
    int dst = offsets[(long)S * B + b];
    int end = dst + counts[(long)S * B + b];
    if (end < cap) cap = end;
    for (int r0 = 0; r0 < sp.rows; r0 += 32) {
        int r = r0 + lane;
        unsigned valid = __ballot_sync(0xffffffffu, r < sp.rows && row[r * sp.width] != 0.0f);
        for (; valid && dst < cap; valid &= valid - 1, dst++) {
            const float* src = row + (r0 + __ffs(valid) - 1) * sp.width;
            bf16* out = packed + (long)dst * sp.kpad;
            int id = sp.id_col >= 0 ? embedding_id(src[sp.id_col]) : 0;
            for (int k = lane; k < sp.kpad; k += 32)
                out[k] = tobf(k < sp.features ? src[k] : (sp.id_col >= 0 && k - sp.features == id) ? 1.0f : 0.0f);
            if (lane == 0) { ids[dst] = id; sample[dst] = b; }
        }
    }
}
/* The flat block (+ optional 24-float geo_ext at offset 4812) and the privileged block, as float4 copies. */
static_assert(FLAT % 4 == 0 && GEO_EXT % 4 == 0 && GEO_OFF % 4 == 0 && PRIV % 4 == 0 && PRIV_OFF % 4 == 0 && STRIDE % 4 == 0, "pack_flat copies float4");
__global__ void pack_flat(const float* input, Gather g, int B, int geo_ext, float4* flat, float4* priv) {
    constexpr int F4 = FLAT / 4, G4 = GEO_EXT / 4, P4 = PRIV / 4;
    const int FI4 = F4 + (geo_ext ? G4 : 0);
    const int tot = FI4 + P4;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * tot) return;
    int b = i / tot, c = i - b * tot;
    const float4* row = (const float4*)row_ptr(input, g, b);
    if (c < F4) flat[(long)b * FI4 + c] = row[c];
    else if (c < FI4) flat[(long)b * FI4 + c] = row[GEO_OFF / 4 + (c - F4)];
    else priv[(long)b * P4 + (c - FI4)] = row[PRIV_OFF / 4 + (c - FI4)];
}
__global__ void to_bf16(const float* src, bf16* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = tobf(src[i]);
}
/* [W1 (I, features) | E^T (I, IDS) if the set has ids] -> bf16 (I, kpad), zero padded. */
__global__ void pack_w1(const float* w1, int features, const float* E, bf16* dst, int I, int kpad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= I * kpad) return;
    int r = i / kpad, c = i - r * kpad;
    float v = c < features ? w1[r * features + c] : (E && c - features < IDS) ? E[(long)(c - features) * I + r] : 0.0f;
    dst[i] = tobf(v);
}
/* wgrad_embedding (IDS, I) (+)= the one-hot columns of dW1 (I, K) transposed. */
__global__ void embed_grad_from_w1(const float* dw1, int K, int features, int I, float* out, int accumulate) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= IDS * I) return;
    int id = i / I, c = i - id * I;
    float v = dw1[(long)c * K + features + id];
    out[i] = accumulate ? out[i] + v : v;
}

/* Fixed-order sum of chunk partials (chunks, n, k_full), keeping the first k_keep columns. */
__global__ void reduce_partials(const float* partials, int chunks, long per_chunk, int n, int k_full, int k_keep,
                                float* out, int accumulate) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * k_keep) return;
    int r = i / k_keep, c = i - r * k_keep;
    float sum = 0.0f;
    for (int ch = 0; ch < chunks; ch++) sum += partials[(long)ch * per_chunk + (long)r * k_full + c];
    out[i] = accumulate ? out[i] + sum : sum;
}

/* ---- the set MLPs as cublasLt bf16 GEMMs over the fixed capacity -----------
 * Row-major D (M, N) = epilogue(op(A) op(B) + C) with A, B bf16, fp32
 * accumulation, D bf16 (activations, ReLU fused in the epilogue) or fp32
 * (weight gradients). M is the fixed capacity so the shape is graph-
 * capturable; rows past the count are kept at zero (zero_tail on the packed
 * input, zero_tail / unpool_rows on the gradients) so they contribute
 * nothing. a_t / b_t: the operand is stored transposed (K, M) / (N, K). C,
 * when given, is a bf16 (M, N) addend (beta = 1; unused since the embedding
 * moved into the GEMM, kept for the attention hook). Plans (layouts + the heuristic's first algorithm, split-K
 * restricted to the deterministic workspace reductions) are cached per shape
 * under a mutex: the buffer threads' per-bank chains and the trainer run
 * concurrently. The workspace is allocated once at enc_create. */
struct LtKey {
    int a_t, b_t, M, N, K, lda, ldb, ldd, d_bf16, has_c, epi;
    int ab_f32;        /* A, B fp32 (the flat / FFN GEMMs: TF32 tensor cores per BOPL_TF32, as puf_mm) instead of bf16 */
    const void* aux;   /* RELU_AUX / DRELU bitmask, part of the plan (a descriptor attribute) */
    bool operator==(const LtKey& o) const {
        return a_t == o.a_t && b_t == o.b_t && M == o.M && N == o.N && K == o.K && lda == o.lda && ldb == o.ldb && ldd == o.ldd
            && d_bf16 == o.d_bf16 && has_c == o.has_c && epi == o.epi && ab_f32 == o.ab_f32 && aux == o.aux;
    }
};
struct LtPlan { LtKey key; cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, lc, ld; cublasLtMatmulAlgo_t algo; size_t ws; };
/* A deque: lt_plan hands out references that must survive later push_backs
 * from other threads (a vector reallocation left them dangling). */
static std::deque<LtPlan> g_lt_plans;
static std::mutex g_lt_mutex;
constexpr size_t LT_WS_BYTES = 32u << 20;
static void lt_check(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("Bopl v4 cublasLt ") + what + ": " + cublasLtGetStatusString(st));
}
/* One workspace per stream, as cublas_get_handle keeps one cuBLAS workspace
 * per stream (kernels.cu): split-K algorithms write partial sums there, and
 * the per-bank rollout chain runs v4 forwards concurrently on every buffer's
 * stream, the bank side streams and (async) the train stream. A single shared
 * workspace (before 2026-10-15) let concurrent GEMMs corrupt each other.
 * Algorithms are still chosen against LT_WS_BYTES (the same choices, so the
 * same results); a stream's workspace is sized to what its algorithms need and
 * grows by a fresh allocation (the old one stays alive: captured graphs hold
 * its pointer). Under a capture it allocates in relaxed mode (cudaMalloc is
 * not a stream operation). */
static void* lt_ws(cudaStream_t stream, size_t need) {
    static thread_local cudaStream_t streams[64];
    static thread_local void* spaces[64];
    static thread_local size_t sizes[64];
    static thread_local int count = 0;
    if (need == 0) return nullptr;
    int i = 0;
    while (i < count && streams[i] != stream) i++;
    if (i < count && sizes[i] >= need) return spaces[i];
    if (i == count) {
        if (count >= 64) throw std::runtime_error("Bopl v4: too many cublasLt streams on one thread");
        streams[count] = stream; spaces[count] = nullptr; sizes[count] = 0; count++;
    }
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cudaThreadExchangeStreamCaptureMode(&mode);
    void* p = nullptr;
    cudaError_t err = cudaMalloc(&p, need);
    cudaThreadExchangeStreamCaptureMode(&mode);
    if (err != cudaSuccess) throw std::runtime_error("Bopl v4: cublasLt workspace allocation failed (" + std::to_string(need >> 10) + " KB)");
    spaces[i] = p; sizes[i] = need;
    return p;
}
static void lt_workspace() {}
/* Candidates for the shape from the heuristic; the first one is used unless
 * the operands are given (eager call, not under capture) in which case the
 * candidates are timed on the stream and the fastest kept: the heuristic's
 * first choice for the long-K weight gradients (512 x 512 output over 12288
 * rows) ran several times slower than its alternatives. BOPL4_LT_TUNE=0
 * keeps the heuristic's choice. */
constexpr int LT_CANDIDATES = 8;
static const LtPlan& lt_plan(cublasLtHandle_t lt, const LtKey& k, const void* A, const void* B, const void* C, void* D, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(g_lt_mutex);
    for (const auto& p : g_lt_plans) if (p.key == k) return p;
    LtPlan p; p.key = k;
    /* column-major: D^T (N, M) = op(B)^T op(A)^T, so cublas's A is our B and its B our A */
    cublasOperation_t ta = k.b_t ? CUBLAS_OP_T : CUBLAS_OP_N, tb = k.a_t ? CUBLAS_OP_T : CUBLAS_OP_N;
    int m = k.N, n = k.M, kk = k.K;
    cudaDataType ab = k.ab_f32 ? CUDA_R_32F : CUDA_R_16BF;
    lt_check(cublasLtMatmulDescCreate(&p.op, k.ab_f32 ? bopl_cublas_compute_type() : CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc");
    lt_check(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta), "transa");
    lt_check(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb), "transb");
    cublasLtEpilogue_t epi = (cublasLtEpilogue_t)k.epi;
    lt_check(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof epi), "epilogue");
    if (k.aux) {   /* one bit per element, N bits (a multiple of 128) per packed row */
        int64_t ld = k.N;
        lt_check(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER, &k.aux, sizeof k.aux), "aux pointer");
        lt_check(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD, &ld, sizeof ld), "aux ld");
    }
    lt_check(cublasLtMatrixLayoutCreate(&p.la, ab, ta == CUBLAS_OP_N ? m : kk, ta == CUBLAS_OP_N ? kk : m, k.ldb), "layout A");
    lt_check(cublasLtMatrixLayoutCreate(&p.lb, ab, tb == CUBLAS_OP_N ? kk : n, tb == CUBLAS_OP_N ? n : kk, k.lda), "layout B");
    cudaDataType dt = k.d_bf16 ? CUDA_R_16BF : CUDA_R_32F;
    lt_check(cublasLtMatrixLayoutCreate(&p.lc, dt, m, n, k.ldd), "layout C");
    lt_check(cublasLtMatrixLayoutCreate(&p.ld, dt, m, n, k.ldd), "layout D");
    cublasLtMatmulPreference_t pref;
    lt_check(cublasLtMatmulPreferenceCreate(&pref), "preference");
    size_t ws = LT_WS_BYTES;
    lt_check(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws), "workspace");
    uint32_t red = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE | CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE;   /* no in-place atomics: deterministic */
    lt_check(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red, sizeof red), "reduction");
    cublasLtMatmulHeuristicResult_t results[LT_CANDIDATES]; int found = 0;
    lt_check(cublasLtMatmulAlgoGetHeuristic(lt, p.op, p.la, p.lb, p.lc, p.ld, pref, LT_CANDIDATES, results, &found), "heuristic");
    cublasLtMatmulPreferenceDestroy(pref);
    if (found < 1) {
        cublasLtMatmulDescDestroy(p.op); cublasLtMatrixLayoutDestroy(p.la); cublasLtMatrixLayoutDestroy(p.lb); cublasLtMatrixLayoutDestroy(p.lc); cublasLtMatrixLayoutDestroy(p.ld);
        throw std::runtime_error("Bopl v4 cublasLt: no algorithm for M=" + std::to_string(k.M) + " N=" + std::to_string(k.N) + " K=" + std::to_string(k.K) + " epilogue " + std::to_string(k.epi));
    }
    int best = 0;
    cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &capturing);
    /* BOPL_V4_LT_TUNE=0: the heuristic's first candidate, not the fastest by timing (which a busy GPU can flip between
     * runs, moving results in the last bits): for bitwise A/B gates between builds. */
    if (found > 1 && A && C != D && capturing == cudaStreamCaptureStatusNone && env_int("BOPL_V4_LT_TUNE", 1)) {   /* time the candidates once per shape (never under capture or C==D) */
        float alpha = 1.0f, beta = C ? 1.0f : 0.0f;
        cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
        float best_ms = 1e30f;
        for (int i = 0; i < found; i++) {
            float ms_min = 1e30f;
            for (int rep = 0; rep < 3; rep++) {
                cudaEventRecord(t0, stream);
                if (cublasLtMatmul(lt, p.op, &alpha, B, p.la, A, p.lb, &beta, C ? C : D, p.lc, D, p.ld, &results[i].algo, lt_ws(stream, results[i].workspaceSize), results[i].workspaceSize, stream) != CUBLAS_STATUS_SUCCESS) { (void)cudaGetLastError(); ms_min = 1e30f; break; }
                cudaEventRecord(t1, stream);
                cudaEventSynchronize(t1);
                float ms = 0; cudaEventElapsedTime(&ms, t0, t1); ms_min = std::min(ms_min, ms);
            }
            if (ms_min < best_ms) { best_ms = ms_min; best = i; }
        }
        cudaEventDestroy(t0); cudaEventDestroy(t1);
        if (env_int("BOPL_V4_MEMLOG", 0))
            fprintf(stderr, "bopl v4 cublasLt: M=%d N=%d K=%d %s%s%s: candidate %d of %d, %.3f ms\n", k.M, k.N, k.K, k.a_t ? "A^T " : "", k.b_t ? "B^T " : "",
                    k.d_bf16 ? "bf16 out" : "fp32 out", best, found, best_ms);
    }
    p.algo = results[best].algo;
    p.ws = results[best].workspaceSize;
    g_lt_plans.push_back(p);
    return g_lt_plans.back();
}
/* epi: DEFAULT, RELU, RELU_AUX (ReLU, writing its bitmask to aux) or DRELU
 * (multiply by the bitmask read from aux). C: an addend of D's type (beta 1). */
static void lt_matmul(const LtKey& key, const void* A, const void* B, const void* C, void* D, cudaStream_t stream) {
    cublasLtHandle_t lt = (cublasLtHandle_t)cublas_get_handle(stream);
    const LtPlan& p = lt_plan(lt, key, A, B, C, D, stream);
    float alpha = 1.0f, beta = C ? 1.0f : 0.0f;
    lt_check(cublasLtMatmul(lt, p.op, &alpha, B, p.la, A, p.lb, &beta, C ? C : D, p.lc, D, p.ld, &p.algo, lt_ws(stream, p.ws), p.ws, stream), "matmul");
}
static void lt_gemm(bool a_t, bool b_t, int M, int N, int K, const bf16* A, int lda, const bf16* B, int ldb,
                    const void* C, void* D, int ldd, bool d_bf16, cublasLtEpilogue_t epi, cudaStream_t stream, void* aux = nullptr) {
    lt_matmul({a_t, b_t, M, N, K, lda, ldb, ldd, d_bf16, C != nullptr, (int)epi, 0, aux}, A, B, C, D, stream);
}
/* fp32 operands and output (the compute type follows BOPL_TF32 like puf_mm). */
static void lt_gemm32(bool a_t, bool b_t, int M, int N, int K, const float* A, int lda, const float* B, int ldb,
                      const float* C, float* D, int ldd, cublasLtEpilogue_t epi, cudaStream_t stream, void* aux = nullptr) {
    lt_matmul({a_t, b_t, M, N, K, lda, ldb, ldd, 0, C != nullptr, (int)epi, 1, aux}, A, B, C, D, stream);
}
/* Zero the packed rows [total, cap) of one or two (rows2 nullable) row
 * matrices so the GEMMs over the capacity see finite zeros. */
__global__ void zero_tail(bf16* rows, int K, bf16* rows2, int K2, const int* totals, int total_index, int cap) {
    int total = totals[total_index];
    long n = (long)(cap - total) * K, n2 = rows2 ? (long)(cap - total) * K2 : 0;
    bf16* tail = rows + (long)total * K; bf16* tail2 = rows2 + (long)total * K2;
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n + n2; i += (long)gridDim.x * blockDim.x)
        (i < n ? tail[i] : tail2[i - n]) = tobf(0.0f);
}
/* g[i] = g[i] where act[i] > 0 else 0, in place (rows past the count have act == 0):
 * the ReLU backward for sets whose capacity is below LT_AUX_MIN_ROWS. Above it
 * the h1 GEMM's RELU_AUX epilogue writes a bitmask and the dh1 GEMM's DRELU
 * epilogue applies it, saving this pass over cap x I (~0.7 ms at B=12288).
 * The threshold: cublasLt's small-M RELU_AUX kernels round the epilogue
 * differently from RELU (double rounding, ~1 bf16 ulp on h1, enough to flip
 * max-pool winners against the oracle); from M=1600 up they agree exactly
 * (measured K=32/48/128, M=64..73728). */
constexpr int LT_AUX_MIN_ROWS = 2048;
__global__ void mask_rows(bf16* g, const bf16* act, long n) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i < n && !(bf(act[i]) > 0.0f)) g[i] = tobf(0.0f);
}
/* Eight elements per thread (n a multiple of 8, 16-byte aligned rows): one 16-byte
 * load of each operand and one store, the same values (the scalar form issued
 * 2-byte accesses and ran 0.18 ms per entity-set call). */
__global__ void mask_rows8(bf16* __restrict__ g, const bf16* __restrict__ act, long n8) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n8) return;
    uint4 gv = reinterpret_cast<const uint4*>(g)[i], av = reinterpret_cast<const uint4*>(act)[i];
    bf16* gp = reinterpret_cast<bf16*>(&gv); const bf16* ap = reinterpret_cast<const bf16*>(&av);
    #pragma unroll
    for (int j = 0; j < 8; j++) if (!(bf(ap[j]) > 0.0f)) gp[j] = tobf(0.0f);
    reinterpret_cast<uint4*>(g)[i] = gv;
}
static int grid_long(long n) { return (int)((n + BLOCK_SIZE - 1) / BLOCK_SIZE); }

/* ---- pooling -------------------------------------------------------------- */
/* joined[b][col0 + s*2D + c] = max, [.. + D + c] = mean over the sample's rows. */
__global__ void pool_rows(const bf16* h2, int D, const int* offsets, const int* counts, int cap, int total_index,
                          const int* totals, float* joined, int ldj, int col0, signed char* winner, int mean_pool) {
    int b = blockIdx.x, c = threadIdx.x;
    int off = offsets[b], n = counts[b], total = totals[total_index];
    if (off + n > total) n = max(0, total - off);   /* rows past the capacity were dropped */
    float best = 0.0f, sum = 0.0f; int win = -1;
    for (int r = 0; r < n; r++) {
        float v = bf(h2[(long)(off + r) * D + c]);
        if (v > best) { best = v; win = r; }
        sum += v;
    }
    joined[(long)b * ldj + col0 + c] = best;
    joined[(long)b * ldj + col0 + D + c] = (mean_pool && n > 0) ? sum / n : 0.0f;
    winner[(long)b * D + c] = (signed char)win;
    (void)cap;
}
/* dh2[off + r][c] = ReLU'(h2) * (winner == r ? gmax : 0) + gmean / n for the
 * sample's rows: one block per sample like pool_rows (the per-packed-row form
 * was latency bound on its sample -> offsets/counts/winner load chain). Rows
 * past the count are zeroed separately (zero_tail). The winner is the row
 * index within the sample (-1: none), at most 63 (cache_pack's two ballots),
 * kept as int8. */
__global__ void unpool_rows(const bf16* h2, bf16* dh2, int D, const int* offsets, const int* counts, const int* totals,
                            int total_index, const float* grad_joined, int ldj, int col0, const signed char* winner, int mean_pool) {
    int b = blockIdx.x, c = threadIdx.x;
    int off = offsets[b], n = counts[b], total = totals[total_index];
    if (off + n > total) n = max(0, total - off);
    int win = winner[(long)b * D + c];
    float gmax = grad_joined[(long)b * ldj + col0 + c];
    float gmean = (mean_pool && n > 0) ? grad_joined[(long)b * ldj + col0 + D + c] / n : 0.0f;
    for (int r = 0; r < n; r++) {
        long i = (long)(off + r) * D + c;
        float g = gmean + (win == r ? gmax : 0.0f);
        dh2[i] = tobf(bf(h2[i]) > 0.0f ? g : 0.0f);
    }
}
/* The same pools with 4 columns per thread (8-byte bf16 loads, float4 / 4-byte
 * winner stores): POOL_SAMPLES samples per block of POOL_THREADS, sample = warp when
 * D = 128. Column c's max / sum / winner are the same sequential scan over the
 * rows as pool_rows / unpool_rows, so the results are bit-identical; the
 * thread count per pass is a quarter (the scalar forms issued 2-byte loads).
 * The rows are loaded POOL_BATCH at a time ahead of their (sequential) use:
 * one load in flight per thread left the scans latency bound (~300 GB/s).
 * Used when D % 4 == 0 and D / 4 divides POOL_THREADS.
 * In training, with D % 128 == 0 (a warp per 128 columns of one sample),
 * pool_rows4 also writes h2 > 0 as a bitmask `pos` (cap, D / 32): per 128
 * columns 4 ballot words, word j's bit l column 4 l + j. unpool_rows4 reads
 * those 16 bytes per row and warp (a broadcast) in place of h2's 256: the
 * same predicate on the same bf16 values, so dh2 is bit-identical. */
constexpr int POOL_THREADS = 128, POOL_BATCH = 4;
__device__ __forceinline__ void bf4_load(const bf16* p, float* v) {
    uint2 u = *reinterpret_cast<const uint2*>(p);
    __nv_bfloat162 lo = *reinterpret_cast<__nv_bfloat162*>(&u.x), hi = *reinterpret_cast<__nv_bfloat162*>(&u.y);
    v[0] = __low2float(lo); v[1] = __high2float(lo); v[2] = __low2float(hi); v[3] = __high2float(hi);
}
__device__ __forceinline__ void bf4_store(bf16* p, const float* v) {
    __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]), hi = __floats2bfloat162_rn(v[2], v[3]);
    uint2 u; u.x = *reinterpret_cast<unsigned*>(&lo); u.y = *reinterpret_cast<unsigned*>(&hi);
    *reinterpret_cast<uint2*>(p) = u;
}
__device__ __forceinline__ unsigned pack_win4(const int* w) {
    return (unsigned)(w[0] & 0xff) | (unsigned)(w[1] & 0xff) << 8 | (unsigned)(w[2] & 0xff) << 16 | (unsigned)(w[3] & 0xff) << 24;
}
__global__ void __launch_bounds__(POOL_THREADS) pool_rows4(const bf16* __restrict__ h2, int D, const int* offsets, const int* counts, int total_index,
                                                          const int* totals, float* __restrict__ joined, int ldj, int col0, signed char* __restrict__ winner, int mean_pool, int B,
                                                          uint4* __restrict__ pos) {
    const int tps = D / 4;   /* threads per sample */
    const int b = blockIdx.x * (POOL_THREADS / tps) + threadIdx.x / tps, c = (threadIdx.x % tps) * 4;
    if (b >= B) return;
    int off = offsets[b], n = counts[b], total = totals[total_index];
    if (off + n > total) n = max(0, total - off);
    float best[4] = {0.0f, 0.0f, 0.0f, 0.0f}, sum[4] = {0.0f, 0.0f, 0.0f, 0.0f}; int win[4] = {-1, -1, -1, -1};
    const bf16* p = h2 + (long)off * D + c;
    for (int r0 = 0; r0 < n; r0 += POOL_BATCH) {
        float v[POOL_BATCH][4];
        #pragma unroll
        for (int q = 0; q < POOL_BATCH; q++) if (r0 + q < n) bf4_load(p + (long)(r0 + q) * D, v[q]);
        #pragma unroll
        for (int q = 0; q < POOL_BATCH; q++) {
            if (r0 + q >= n) break;
            #pragma unroll
            for (int j = 0; j < 4; j++) { if (v[q][j] > best[j]) { best[j] = v[q][j]; win[j] = r0 + q; } sum[j] += v[q][j]; }
            if (pos) {   /* warp-uniform: the warp is one sample's 128 columns */
                const uint4 m = make_uint4(__ballot_sync(0xffffffffu, v[q][0] > 0.0f), __ballot_sync(0xffffffffu, v[q][1] > 0.0f),
                                           __ballot_sync(0xffffffffu, v[q][2] > 0.0f), __ballot_sync(0xffffffffu, v[q][3] > 0.0f));
                if ((threadIdx.x & 31) == 0) pos[((long)(off + r0 + q) * D + c) / 128] = m;
            }
        }
    }
    *reinterpret_cast<float4*>(joined + (long)b * ldj + col0 + c) = make_float4(best[0], best[1], best[2], best[3]);
    float4 m = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (mean_pool && n > 0) m = make_float4(sum[0] / n, sum[1] / n, sum[2] / n, sum[3] / n);
    *reinterpret_cast<float4*>(joined + (long)b * ldj + col0 + D + c) = m;
    *reinterpret_cast<unsigned*>(winner + (long)b * D + c) = pack_win4(win);
}
__global__ void __launch_bounds__(POOL_THREADS) unpool_rows4(const bf16* __restrict__ h2, bf16* __restrict__ dh2, int D, const int* offsets, const int* counts, const int* totals,
                                                            int total_index, const float* __restrict__ grad_joined, int ldj, int col0, const signed char* __restrict__ winner, int mean_pool, int B,
                                                            const uint4* __restrict__ pos) {
    const int tps = D / 4;
    const int b = blockIdx.x * (POOL_THREADS / tps) + threadIdx.x / tps, c = (threadIdx.x % tps) * 4;
    if (b >= B) return;
    int off = offsets[b], n = counts[b], total = totals[total_index];
    if (off + n > total) n = max(0, total - off);
    char4 w4 = *reinterpret_cast<const char4*>(winner + (long)b * D + c);
    float4 gm4 = *reinterpret_cast<const float4*>(grad_joined + (long)b * ldj + col0 + c);
    float gmax[4] = {gm4.x, gm4.y, gm4.z, gm4.w}, gmean[4] = {0.0f, 0.0f, 0.0f, 0.0f}; int win[4] = {w4.x, w4.y, w4.z, w4.w};
    if (mean_pool && n > 0) {
        float4 t = *reinterpret_cast<const float4*>(grad_joined + (long)b * ldj + col0 + D + c);
        gmean[0] = t.x / n; gmean[1] = t.y / n; gmean[2] = t.z / n; gmean[3] = t.w / n;
    }
    const long base = (long)off * D + c;
    if (pos) {
        const int bit = threadIdx.x & 31;
        const uint4* m = pos + base / 128;
        for (int r0 = 0; r0 < n; r0 += POOL_BATCH) {
            uint4 u[POOL_BATCH];
            #pragma unroll
            for (int q = 0; q < POOL_BATCH; q++) if (r0 + q < n) u[q] = m[(long)(r0 + q) * D / 128];
            #pragma unroll
            for (int q = 0; q < POOL_BATCH; q++) {
                if (r0 + q >= n) break;
                int r = r0 + q;
                const unsigned w[4] = {u[q].x, u[q].y, u[q].z, u[q].w};
                float g[4];
                #pragma unroll
                for (int j = 0; j < 4; j++) { float gg = gmean[j] + (win[j] == r ? gmax[j] : 0.0f); g[j] = w[j] >> bit & 1 ? gg : 0.0f; }
                bf4_store(dh2 + base + (long)r * D, g);
            }
        }
        return;
    }
    for (int r0 = 0; r0 < n; r0 += POOL_BATCH) {
        float v[POOL_BATCH][4];
        #pragma unroll
        for (int q = 0; q < POOL_BATCH; q++) if (r0 + q < n) bf4_load(h2 + base + (long)(r0 + q) * D, v[q]);
        #pragma unroll
        for (int q = 0; q < POOL_BATCH; q++) {
            if (r0 + q >= n) break;
            int r = r0 + q;
            float g[4];
            #pragma unroll
            for (int j = 0; j < 4; j++) { float gg = gmean[j] + (win[j] == r ? gmax[j] : 0.0f); g[j] = v[q][j] > 0.0f ? gg : 0.0f; }
            bf4_store(dh2 + base + (long)r * D, g);
        }
    }
}
static bool pool4_ok(int D, int ldj, int col0) { return D % 4 == 0 && POOL_THREADS % (D / 4) == 0 && ldj % 4 == 0 && col0 % 4 == 0; }
static int pool4_grid(int D, int B) { int per = POOL_THREADS / (D / 4); return (B + per - 1) / per; }
/* The training forward's set MLP and pool_rows4 in one kernel (D = 128,
 * I = 64, K = kpad <= 96): h1 = ReLU(X W1^T) is written (dW2 and the
 * backward's ReLU' read it), h2 = ReLU(h1 W2^T) never is, so the h1 GEMM's
 * read of h1, the h2 write and pool_rows4's read go. A warp owns a run of
 * consecutive samples (balanced by rows + samples), i.e. one contiguous run of
 * packed rows, and walks it 16 rows at a time: bf16 mma.sync m16n8k16 (fp32
 * accumulators from zero, the k16 steps in order: cuBLASLt's bf16 kernels for
 * these shapes, every candidate lt_plan can pick, give the same bits) for h1, ReLU and bf16 rounding; the h1
 * C fragments are h2's A fragments as they stand (column tiles 2 ks, 2 ks + 1
 * are k16 step ks); h2 by mma the same way, ReLU, bf16 rounding, the 16 x 128
 * tile staged in shared memory, then pool_rows4's per-column scan over those
 * rows in order (lane = 4 columns, the sample's best / winner / sum carried
 * across tiles and flushed at its last row), and the same h2 > 0 bitmask. h1,
 * the pools, winners and bitmask are bit-identical to the two GEMMs +
 * pool_rows4. W2 (16 KB) and the per-warp stages (4 KB) are unpadded with
 * their 16-byte chunks XOR-swizzled by row & 7, W1's rows padded to K + 8:
 * conflict-free ldmatrix, fragment stores and row reads. 16 warps and ~85-93 KB
 * a block: one block per SM, launched as one wave over the stream's SMs (a
 * partial last wave cost up to 30%, a fixed spw on correlated counts ~2x).
 * 16 SMs, the entity set's ~450k rows: ~650 (h1 GEMM) + ~470 (h2 + pools)
 * -> ~770 us standalone, ~720 us in the trainer. */
constexpr int H2P_WARPS = 8, SMP_WARPS = 16, H2P_D = 128, H2P_I = 64, SMP_KMAX = 96;
__device__ __forceinline__ int h2p_chunk(int row, int chunk) { return chunk ^ (row & 7); }
__device__ __forceinline__ void h2p_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void h2p_ldsm4(uint32_t* r, const void* p) {
    unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void h2p_ldsm2(uint32_t* r, const void* p) {
    unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(s));
}
__device__ __forceinline__ uint32_t bf2_bits(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}
static constexpr int set_mlp_pool_smem(int K) { return (H2P_D * H2P_I + SMP_WARPS * 16 * H2P_D + H2P_I * (K + 8)) * (int)sizeof(bf16); }
template <int K>
__global__ void __launch_bounds__(SMP_WARPS * 32, 1) set_mlp_pool_rows(const bf16* __restrict__ x, const bf16* __restrict__ w1, const bf16* __restrict__ w2,
                                                                      bf16* __restrict__ h1, const int* offsets, const int* counts, int total_index, const int* totals,
                                                                      float* __restrict__ joined, int ldj, int col0, signed char* __restrict__ winner, int mean_pool,
                                                                      int B, uint4* __restrict__ pos, bf16* __restrict__ h2_out) {
    constexpr int LDW1 = K + 8, KS = K / 16;
    extern __shared__ __align__(16) bf16 smp_smem[];
    bf16* sw = smp_smem;                              /* W2 (D, I), swizzled */
    bf16* sw1 = sw + H2P_D * H2P_I + SMP_WARPS * 16 * H2P_D;   /* W1 (I, K), rows padded */
    for (int i = threadIdx.x; i < H2P_I * K / 8; i += SMP_WARPS * 32) {
        int n = i / (K / 8), k8 = i - n * (K / 8);
        *(uint4*)&sw1[n * LDW1 + k8 * 8] = *(const uint4*)&w1[n * K + k8 * 8];
    }
    for (int i = threadIdx.x; i < H2P_D * H2P_I / 8; i += SMP_WARPS * 32) {
        int n = i / (H2P_I / 8), k8 = i - n * (H2P_I / 8);
        *(uint4*)&sw[n * H2P_I + h2p_chunk(n, k8) * 8] = *(const uint4*)&w2[n * H2P_I + k8 * 8];
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    /* the cost-balanced split: sample b at key(b) = min(offsets[b], total) + b (its rows plus one for its flush), warp w takes the keys in
     * [w R, (w + 1) R), the last warp all after (consecutive samples' row counts are correlated: a fixed spw per warp leaves one wave ragged) */
    const int total = totals[total_index], nw = gridDim.x * SMP_WARPS, wi = blockIdx.x * SMP_WARPS + warp;
    const long R = ((long)total + B + nw - 1) / nw;
    auto first_at = [&](long k) {
        int lo = 0, hi = B;
        while (lo < hi) { int m = (lo + hi) >> 1; if ((long)min(offsets[m], total) + m < k) lo = m + 1; else hi = m; }
        return lo;
    };
    const int b0 = first_at(wi * R), b_end = wi == nw - 1 ? B : first_at((wi + 1) * R);
    if (b0 >= b_end) return;
    auto rows_of = [&](int b) { int off = offsets[b], n = counts[b]; return off + n > total ? max(0, total - off) : n; };
    const int r_begin = offsets[b0];
    const int r_stop = max(r_begin, min(total, offsets[b_end - 1] + rows_of(b_end - 1)));
    bf16* stw = sw + H2P_D * H2P_I + warp * 16 * H2P_D;
    const int c = lane * 4;
    float best[4], sum[4]; int win[4];
    auto reset = [&]() {
        #pragma unroll
        for (int j = 0; j < 4; j++) { best[j] = 0.0f; sum[j] = 0.0f; win[j] = -1; }
    };
    int cur = b0, cur_n = rows_of(b0), r_in = 0;
    auto flush = [&]() {   /* sample cur is complete: its pools as pool_rows4 writes them */
        *reinterpret_cast<float4*>(joined + (long)cur * ldj + col0 + c) = make_float4(best[0], best[1], best[2], best[3]);
        float4 m = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (mean_pool && cur_n > 0) m = make_float4(sum[0] / cur_n, sum[1] / cur_n, sum[2] / cur_n, sum[3] / cur_n);
        *reinterpret_cast<float4*>(joined + (long)cur * ldj + col0 + H2P_D + c) = m;
        *reinterpret_cast<unsigned*>(winner + (long)cur * H2P_D + c) = pack_win4(win);
    };
    auto advance = [&]() {   /* past every complete sample, empty ones included (warp-uniform) */
        while (cur < b_end && r_in >= cur_n) { flush(); cur++; r_in = 0; reset(); if (cur < b_end) cur_n = rows_of(cur); }
    };
    reset();
    advance();
    uint32_t ax[KS][4];
    auto load_x = [&](int r0) {   /* A fragments of X: rows r0 + g, r0 + g + 8, k = 16 ks + 2 t (+ 8); rows past the run 0 */
        const int ra = r0 + g, rb = ra + 8;
        const bool va = ra < r_stop, vb = rb < r_stop;
        const bf16* pa = x + (long)ra * K + 2 * t;
        const bf16* pb = x + (long)rb * K + 2 * t;
        #pragma unroll
        for (int ks = 0; ks < KS; ks++) {
            ax[ks][0] = va ? *(const uint32_t*)(pa + 16 * ks) : 0u;
            ax[ks][1] = vb ? *(const uint32_t*)(pb + 16 * ks) : 0u;
            ax[ks][2] = va ? *(const uint32_t*)(pa + 16 * ks + 8) : 0u;
            ax[ks][3] = vb ? *(const uint32_t*)(pb + 16 * ks + 8) : 0u;
        }
    };
    if (r_begin < r_stop) load_x(r_begin);
    for (int r0 = r_begin; r0 < r_stop; r0 += 16) {
        uint32_t a[4][4];   /* h2's A fragments: h1's bf16 C fragments */
        const bool va = r0 + g < r_stop, vb = r0 + g + 8 < r_stop;
        #pragma unroll
        for (int j = 0; j < H2P_I / 8; j++) {   /* h1 column tile j: 8 columns */
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < KS; ks += 2) {
                uint32_t bq[4];
                if (ks + 1 < KS) {
                    h2p_ldsm4(bq, sw1 + (j * 8 + (lane & 7)) * LDW1 + (2 * ks + (lane >> 3)) * 8);
                    h2p_mma(acc, ax[ks], bq[0], bq[1]);
                    h2p_mma(acc, ax[ks + 1], bq[2], bq[3]);
                } else {
                    h2p_ldsm2(bq, sw1 + (j * 8 + (lane & 7)) * LDW1 + (2 * ks + ((lane >> 3) & 1)) * 8);
                    h2p_mma(acc, ax[ks], bq[0], bq[1]);
                }
            }
            const uint32_t lo = bf2_bits(fmaxf(acc[0], 0.0f), fmaxf(acc[1], 0.0f)), hi = bf2_bits(fmaxf(acc[2], 0.0f), fmaxf(acc[3], 0.0f));
            if (va) *reinterpret_cast<uint32_t*>(h1 + (long)(r0 + g) * H2P_I + j * 8 + 2 * t) = lo;
            if (vb) *reinterpret_cast<uint32_t*>(h1 + (long)(r0 + g + 8) * H2P_I + j * 8 + 2 * t) = hi;
            a[j >> 1][(j & 1) * 2] = lo;
            a[j >> 1][(j & 1) * 2 + 1] = hi;
        }
        if (r0 + 16 < r_stop) load_x(r0 + 16);   /* the next tile's loads in flight during h2 and the scan */
        #pragma unroll
        for (int nt = 0; nt < H2P_D / 8; nt += 2) {   /* two 8-column tiles at a time */
            uint32_t bq[2][8];
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                const int n = (nt + u) * 8 + (lane & 7);
                h2p_ldsm4(bq[u], sw + n * H2P_I + h2p_chunk(n, lane >> 3) * 8);
                h2p_ldsm4(bq[u] + 4, sw + n * H2P_I + h2p_chunk(n, 4 + (lane >> 3)) * 8);
            }
            float acc[2][4] = {};
            #pragma unroll
            for (int ks = 0; ks < 4; ks++)
                #pragma unroll
                for (int u = 0; u < 2; u++) h2p_mma(acc[u], a[ks], bq[u][2 * ks], bq[u][2 * ks + 1]);
            #pragma unroll
            for (int u = 0; u < 2; u++) {
                __nv_bfloat162 lo = __floats2bfloat162_rn(fmaxf(acc[u][0], 0.0f), fmaxf(acc[u][1], 0.0f));
                __nv_bfloat162 hi = __floats2bfloat162_rn(fmaxf(acc[u][2], 0.0f), fmaxf(acc[u][3], 0.0f));
                *reinterpret_cast<__nv_bfloat162*>(stw + g * H2P_D + h2p_chunk(g, nt + u) * 8 + 2 * t) = lo;
                *reinterpret_cast<__nv_bfloat162*>(stw + (g + 8) * H2P_D + h2p_chunk(g, nt + u) * 8 + 2 * t) = hi;
            }
        }
        __syncwarp();
        const int nq = min(16, r_stop - r0);
        for (int q = 0; q < nq; q++) {
            float v[4];
            const bf16* src_h2 = stw + q * H2P_D + h2p_chunk(q, lane >> 1) * 8 + (lane & 1) * 4;
            bf4_load(src_h2, v);
            if (h2_out) *reinterpret_cast<uint2*>(h2_out + (long)(r0 + q) * H2P_D + c) = *reinterpret_cast<const uint2*>(src_h2);
            #pragma unroll
            for (int j = 0; j < 4; j++) { if (v[j] > best[j]) { best[j] = v[j]; win[j] = r_in; } sum[j] += v[j]; }
            const uint4 m = make_uint4(__ballot_sync(0xffffffffu, v[0] > 0.0f), __ballot_sync(0xffffffffu, v[1] > 0.0f),
                                       __ballot_sync(0xffffffffu, v[2] > 0.0f), __ballot_sync(0xffffffffu, v[3] > 0.0f));
            if (lane == 0) pos[r0 + q] = m;
            r_in++;
            advance();
        }
        __syncwarp();
    }
}
/* SMs of the stream's partition (the train green context's under BOPL_GPU_SPLIT; the device's otherwise) */
static int stream_sms(cudaStream_t stream) {
    thread_local cudaStream_t last = nullptr;
    thread_local int sms = 0;
    if (sms == 0 || stream != last) {
        CUcontext ctx;
        CUdevResource r;
        if (cuStreamGetCtx((CUstream)stream, &ctx) == CUDA_SUCCESS && cuCtxGetDevResource(ctx, &r, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS) sms = (int)r.sm.smCount;
        else { int dev = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev); }
        last = stream;
    }
    return std::max(sms, 1);
}
template <int K>
static void set_mlp_pool_launch(const bf16* x, const bf16* w1, const bf16* w2, bf16* h1, const int* offsets, const int* counts, int total_index, const int* totals,
                                float* joined, int ldj, int col0, signed char* winner, int mean_pool, int B, uint4* pos, bf16* h2_out, cudaStream_t stream) {
    static std::once_flag once;
    std::call_once(once, [] { cudaFuncSetAttribute(set_mlp_pool_rows<K>, cudaFuncAttributeMaxDynamicSharedMemorySize, set_mlp_pool_smem(K)); });
    /* one wave: a block per SM */
    set_mlp_pool_rows<K><<<stream_sms(stream), SMP_WARPS * 32, set_mlp_pool_smem(K), stream>>>(x, w1, w2, h1, offsets, counts, total_index, totals,
                                                                                               joined, ldj, col0, winner, mean_pool, B, pos, h2_out);
}
static void set_mlp_pool(int K, const bf16* x, const bf16* w1, const bf16* w2, bf16* h1, const int* offsets, const int* counts, int total_index, const int* totals,
                         float* joined, int ldj, int col0, signed char* winner, int mean_pool, int B, uint4* pos, bf16* h2_out, cudaStream_t stream) {
    switch (K) {
        case 16: set_mlp_pool_launch<16>(x, w1, w2, h1, offsets, counts, total_index, totals, joined, ldj, col0, winner, mean_pool, B, pos, h2_out, stream); break;
        case 32: set_mlp_pool_launch<32>(x, w1, w2, h1, offsets, counts, total_index, totals, joined, ldj, col0, winner, mean_pool, B, pos, h2_out, stream); break;
        case 48: set_mlp_pool_launch<48>(x, w1, w2, h1, offsets, counts, total_index, totals, joined, ldj, col0, winner, mean_pool, B, pos, h2_out, stream); break;
        case 64: set_mlp_pool_launch<64>(x, w1, w2, h1, offsets, counts, total_index, totals, joined, ldj, col0, winner, mean_pool, B, pos, h2_out, stream); break;
        case 80: set_mlp_pool_launch<80>(x, w1, w2, h1, offsets, counts, total_index, totals, joined, ldj, col0, winner, mean_pool, B, pos, h2_out, stream); break;
        default: set_mlp_pool_launch<96>(x, w1, w2, h1, offsets, counts, total_index, totals, joined, ldj, col0, winner, mean_pool, B, pos, h2_out, stream); break;
    }
}
static bool h2_pool_ok(int D, int I, int ldj, int col0) { return D == H2P_D && I == H2P_I && pool4_ok(D, ldj, col0); }
static bool set_mlp_pool_ok(int K, int D, int I, int ldj, int col0) { return K % 16 == 0 && K >= 16 && K <= SMP_KMAX && h2_pool_ok(D, I, ldj, col0); }
/* The training backward's unpool_rows4 + dh1 = (dh2 W2) * ReLU'(h1) (the GEMM
 * and mask_rows8) in one kernel, set_mlp_pool_rows' counterpart: a warp owns
 * consecutive samples' rows and walks them 16 at a time, writes dh2 as
 * unpool_rows4 does (dW2 still reads it) and stages it swizzled in shared
 * memory, then bf16 mma.sync m16n8k16 over the 8 k16 steps in order (the
 * NN dh1 GEMM's candidates give the same bits) with W2 transposed by
 * ldmatrix.trans, zeroes where h1 <= 0 before the bf16 rounding (mask_rows8
 * zeroes the rounded value: the same bits) and writes dh1. Rows past the
 * total are left to zero_tail. Two blocks of 8 warps per SM, launched as one
 * wave over the stream's SMs. 16 SMs, the entity set: 257 (unpool) + 469
 * (GEMM) + 247 (mask) -> ~575 us. */
__device__ __forceinline__ void h2p_ldsm4t(uint32_t* r, const void* p) {
    unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__global__ void __launch_bounds__(H2P_WARPS * 32, 2) unpool_dh1_rows(const float* __restrict__ grad_joined, int ldj, int col0, const signed char* __restrict__ winner,
        int mean_pool, const int* offsets, const int* counts, int total_index, const int* totals, const uint4* __restrict__ pos,
        const bf16* __restrict__ w2, const bf16* __restrict__ h1, bf16* __restrict__ dh2, bf16* __restrict__ dh1, int B,
        const bf16* __restrict__ extra_dh2) {
    __shared__ __align__(16) bf16 sw[H2P_D * H2P_I];
    __shared__ __align__(16) bf16 st[H2P_WARPS][16 * H2P_D];
    for (int i = threadIdx.x; i < H2P_D * H2P_I / 8; i += H2P_WARPS * 32) {
        int k = i / (H2P_I / 8), c8 = i - k * (H2P_I / 8);
        *(uint4*)&sw[k * H2P_I + h2p_chunk(k, c8) * 8] = *(const uint4*)&w2[k * H2P_I + c8 * 8];
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    /* the cost-balanced split as set_mlp_pool_rows', a sample weighing three rows here (measured, correlated counts: 1 -> 3 is -14%, 8 is
     * +6%); samples past the total have no rows and go to no warp */
    const int total = totals[total_index], nw = gridDim.x * H2P_WARPS, wi = blockIdx.x * H2P_WARPS + warp;
    const long R = ((long)total + 3L * B + nw - 1) / nw;
    auto first_at = [&](long k) {
        int lo = 0, hi = B;
        while (lo < hi) { int m = (lo + hi) >> 1; if ((long)min(offsets[m], total) + 3L * m < k) lo = m + 1; else hi = m; }
        return lo;
    };
    const int b0 = first_at(wi * R), b_end = first_at((wi + 1) * R);
    if (b0 >= b_end) return;
    auto rows_of = [&](int b) { int off = offsets[b], n = counts[b]; return off + n > total ? max(0, total - off) : n; };
    const int r_begin = offsets[b0];
    const int r_stop = max(r_begin, min(total, offsets[b_end - 1] + rows_of(b_end - 1)));
    /* a window of 32 samples on the lanes: lane i holds sample wb + i's row count, the ones with rows as a bitmask */
    int wb = b0;
    int my_n = wb + lane < b_end ? rows_of(wb + lane) : 0;
    unsigned live = __ballot_sync(0xffffffffu, my_n > 0);
    bf16* stw = st[warp];
    const int c = lane * 4;
    /* the current sample's columns' winner / gmax / gmean, the next sample with rows prefetched */
    float gmax[4], gmean[4]; int win[4];
    char4 nw4; float4 ngm, nmean; int nxt = -1, nxt_n = 0;
    auto prefetch = [&]() {   /* the next sample with rows into the n* registers */
        while (!live && wb + 32 < b_end) { wb += 32; my_n = wb + lane < b_end ? rows_of(wb + lane) : 0; live = __ballot_sync(0xffffffffu, my_n > 0); }
        nxt = live ? __ffs(live) - 1 : -1;
        if (nxt < 0) return;
        live &= live - 1;
        nxt_n = __shfl_sync(0xffffffffu, my_n, nxt);
        const long b = wb + nxt;
        nw4 = *reinterpret_cast<const char4*>(winner + b * H2P_D + c);
        ngm = *reinterpret_cast<const float4*>(grad_joined + b * ldj + col0 + c);
        nmean = mean_pool ? *reinterpret_cast<const float4*>(grad_joined + b * ldj + col0 + H2P_D + c) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    };
    int cur_n = 0, r_in = 0;
    auto take = [&]() {
        cur_n = nxt_n; r_in = 0;
        gmax[0] = ngm.x; gmax[1] = ngm.y; gmax[2] = ngm.z; gmax[3] = ngm.w;
        win[0] = nw4.x; win[1] = nw4.y; win[2] = nw4.z; win[3] = nw4.w;
        gmean[0] = gmean[1] = gmean[2] = gmean[3] = 0.0f;
        if (mean_pool) { gmean[0] = nmean.x / cur_n; gmean[1] = nmean.y / cur_n; gmean[2] = nmean.z / cur_n; gmean[3] = nmean.w / cur_n; }
        prefetch();
    };
    prefetch();
    if (nxt >= 0) take();
    for (int r0 = r_begin; r0 < r_stop; r0 += 16) {
        const int nq = min(16, r_stop - r0);
        /* dh2 rows as unpool_rows4 writes them (the tile's bitmask rows on lanes 0..15), and into the stage; rows past the run 0 */
        const uint4 pm = lane < nq ? pos[r0 + lane] : make_uint4(0u, 0u, 0u, 0u);
        for (int q = 0; q < 16; q++) {
            float gv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const unsigned wb[4] = {__shfl_sync(0xffffffffu, pm.x, q), __shfl_sync(0xffffffffu, pm.y, q),
                                    __shfl_sync(0xffffffffu, pm.z, q), __shfl_sync(0xffffffffu, pm.w, q)};
            if (q < nq) {
                if (r_in >= cur_n) take();
                float ex[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (extra_dh2) bf4_load(extra_dh2 + (long)(r0 + q) * H2P_D + c, ex);
                #pragma unroll
                for (int j = 0; j < 4; j++) { float gg = gmean[j] + (win[j] == r_in ? gmax[j] : 0.0f) + ex[j]; gv[j] = wb[j] >> lane & 1 ? gg : 0.0f; }
                bf4_store(dh2 + (long)(r0 + q) * H2P_D + c, gv);
                r_in++;
            }
            bf4_store(stw + q * H2P_D + h2p_chunk(q, lane >> 1) * 8 + (lane & 1) * 4, gv);
        }
        __syncwarp();
        uint32_t hv[8][2];
        {
            const bool va = r0 + g < r_stop, vb = r0 + g + 8 < r_stop;
            const bf16* pa = h1 + (long)(r0 + g) * H2P_I + 2 * t;
            #pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                hv[nt][0] = va ? *(const uint32_t*)(pa + 8 * nt) : 0u;
                hv[nt][1] = vb ? *(const uint32_t*)(pa + 8 * H2P_I + 8 * nt) : 0u;
            }
        }
        float acc[8][4] = {};
        #pragma unroll
        for (int kp = 0; kp < 8; kp += 2) {   /* k rows 16 kp .. 16 kp + 31: A from the stage, B = W2 transposed by ldmatrix */
            uint32_t a0[4], a1[4];
            const int row = lane & 15;
            h2p_ldsm4(a0, stw + row * H2P_D + h2p_chunk(row, 2 * kp + (lane >> 4)) * 8);
            h2p_ldsm4(a1, stw + row * H2P_D + h2p_chunk(row, 2 * kp + 2 + (lane >> 4)) * 8);
            #pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                uint32_t bq[4];
                const int k = 16 * kp + lane;
                h2p_ldsm4t(bq, sw + k * H2P_I + h2p_chunk(k, nt) * 8);
                h2p_mma(acc[nt], a0, bq[0], bq[1]);
                h2p_mma(acc[nt], a1, bq[2], bq[3]);
            }
        }
        __syncwarp();
        #pragma unroll
        for (int nt = 0; nt < 8; nt++) {
            const __nv_bfloat162 ha = *reinterpret_cast<const __nv_bfloat162*>(&hv[nt][0]), hb = *reinterpret_cast<const __nv_bfloat162*>(&hv[nt][1]);
            float v0 = __low2float(ha) > 0.0f ? acc[nt][0] : 0.0f, v1 = __high2float(ha) > 0.0f ? acc[nt][1] : 0.0f;
            float v2 = __low2float(hb) > 0.0f ? acc[nt][2] : 0.0f, v3 = __high2float(hb) > 0.0f ? acc[nt][3] : 0.0f;
            const int n = 8 * nt + 2 * t;
            if (r0 + g < r_stop) *reinterpret_cast<__nv_bfloat162*>(dh1 + (long)(r0 + g) * H2P_I + n) = __floats2bfloat162_rn(v0, v1);
            if (r0 + g + 8 < r_stop) *reinterpret_cast<__nv_bfloat162*>(dh1 + (long)(r0 + g + 8) * H2P_I + n) = __floats2bfloat162_rn(v2, v3);
        }
    }
}

/* ---- elementwise and LayerNorm ------------------------------------------ */
__global__ void relu_into(const float* src, float* dst, int rows, int cols, int ldd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    int r = i / cols, c = i - r * cols;
    float v = src[i];
    dst[(long)r * ldd + c] = v > 0.0f ? v : 0.0f;
}
/* dst[r][c] = grad[r][c] * (act[r][c] > 0), reading grad with stride ldg. */
__global__ void relu_grad_from(const float* grad, int ldg, const float* act, int lda, float* dst, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    int r = i / cols, c = i - r * cols;
    dst[i] = act[(long)r * lda + c] > 0.0f ? grad[(long)r * ldg + c] : 0.0f;
}
/* Four columns per thread (cols, ldg, lda multiples of 4): float4 loads and
 * stores, the same elementwise values. */
__global__ void relu_grad_from4(const float* grad, int ldg, const float* act, int lda, float* dst, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int c4 = cols >> 2;
    if (i >= rows * c4) return;
    int r = i / c4, c = (i - r * c4) << 2;
    float4 g = *(const float4*)(grad + (long)r * ldg + c), a = *(const float4*)(act + (long)r * lda + c);
    float4 o = make_float4(a.x > 0.0f ? g.x : 0.0f, a.y > 0.0f ? g.y : 0.0f, a.z > 0.0f ? g.z : 0.0f, a.w > 0.0f ? g.w : 0.0f);
    *(float4*)(dst + (long)r * cols + c) = o;
}
/* out[r][c] = bf16(grad[r][c] * (act[r][c] > 0)) for a bf16 activation: the
 * critic block's ReLU backward, written straight into the bf16 GEMM operand. */
__global__ void relu_grad_bf16(const float* grad, const bf16* act, bf16* out, long n) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i < n) out[i] = tobf(bf(act[i]) > 0.0f ? grad[i] : 0.0f);
}
/* Four elements per thread (n a multiple of 4). */
__global__ void relu_grad_bf16x4(const float* grad, const bf16* act, bf16* out, long n4) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 g = *(const float4*)(grad + i * 4);
    uint2 av = *(const uint2*)(act + i * 4);
    const bf16* a = (const bf16*)&av;
    bf16 o[4] = {tobf(bf(a[0]) > 0.0f ? g.x : 0.0f), tobf(bf(a[1]) > 0.0f ? g.y : 0.0f), tobf(bf(a[2]) > 0.0f ? g.z : 0.0f), tobf(bf(a[3]) > 0.0f ? g.w : 0.0f)};
    *(uint2*)(out + i * 4) = *(const uint2*)o;
}
static bool ew4_ok(int cols, int ldg, int lda, const void* g, const void* a, const void* d) {
    return cols % 4 == 0 && ldg % 4 == 0 && lda % 4 == 0 && ((size_t)g & 15) == 0 && ((size_t)a & 15) == 0 && ((size_t)d & 15) == 0;
}
__global__ void add_into(float* dst, const float* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}
/* ---- Native v5 kernels: SiLU, Entity Attention, HL-Gauss Critic, Belief Aux ---- */
__global__ void silu_fwd(const float* __restrict__ pre, float* __restrict__ act, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = pre[i];
    act[i] = x / (1.0f + __expf(-x));
}
__global__ void silu_bwd_inplace(float* __restrict__ g, const float* __restrict__ pre, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = pre[i];
    float s = 1.0f / (1.0f + __expf(-x));
    g[i] *= s * (1.0f + x * (1.0f - s));
}
__global__ void add_relu_grad_from(float* __restrict__ dst, const float* __restrict__ add, const float* __restrict__ act, int lda, int rows, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    int r = i / cols, c = i - r * cols;
    if (act[(long)r * lda + c] > 0.0f) dst[i] += add[i];
}
__global__ void add_masked_bf16(bf16* __restrict__ dh2, const bf16* __restrict__ dh2_attn, const bf16* __restrict__ h2, long n) {
    long i = blockIdx.x * (long)blockDim.x + threadIdx.x;
    if (i < n && bf(h2[i]) > 0.0f) dh2[i] = tobf(bf(dh2[i]) + bf(dh2_attn[i]));
}
__global__ void reduce_cols_sum(const float* __restrict__ x, float* __restrict__ out, int B, int D) {
    int c = blockIdx.x;
    if (c >= D) return;
    float s = 0.0f;
    for (int b = threadIdx.x; b < B; b += blockDim.x) s += x[(long)b * D + c];
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    __shared__ float sm[8];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sm[warp] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (int)(blockDim.x >> 5); w++) tot += sm[w];
        out[c] = tot;
    }
}
/* 4-head context-conditioned gated entity attention: one block per sample, one warp per head (d_head <= 32).
 * kv: (cap, 2*D) bf16 [K (D) | V (D)]; q: (B, D) fp32 = flat_act @ W_q^T; q0: (D,) learned static query.
 * Writes joined[b, col0 + h*dh + c] and saves softmax weights p[(off+r)*H_e + h]. */
constexpr int ENT_ATTN_MAX_H = 8, ENT_ATTN_MAX_R = 64;
__global__ void ent_attn_fwd(const bf16* __restrict__ kv, const float* __restrict__ q, const float* __restrict__ q0,
                             const int* __restrict__ offsets, const int* __restrict__ counts, const int* __restrict__ totals,
                             int total_index, int B, int D, int H_e, float* __restrict__ joined, int ldj, int col0,
                             float* __restrict__ p_out) {
    __shared__ float sc[ENT_ATTN_MAX_H][ENT_ATTN_MAX_R];
    const int b = blockIdx.x, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (b >= B || h >= H_e) return;
    const int dh = D / H_e;
    const int off = offsets[b];
    int n = counts[b];
    const int total = totals[total_index];
    if (off + n > total) n = max(0, total - off);
    if (n > ENT_ATTN_MAX_R) n = ENT_ATTN_MAX_R;
    const int c_off = h * dh;
    const float qv = lane < dh ? (q[(long)b * D + c_off + lane] + q0[c_off + lane]) : 0.0f;
    const float scale = rsqrtf((float)dh);
    float mx = -1e30f;
    for (int r = 0; r < n; r++) {
        float kv_k = lane < dh ? bf(kv[(long)(off + r) * (2 * D) + c_off + lane]) : 0.0f;
        float dot = qv * kv_k;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        dot *= scale;
        if (lane == 0) sc[h][r] = dot;
        if (dot > mx) mx = dot;
    }
    __syncwarp();
    float denom = 0.0f;
    for (int r = 0; r < n; r++) {
        float sr = sc[h][r];
        __syncwarp();
        float e = __expf(sr - mx);
        if (lane == 0) sc[h][r] = e;
        denom += e;
    }
    __syncwarp();
    float inv_d = (n > 0 && denom > 0.0f) ? (1.0f / denom) : 0.0f;
    float out_c = 0.0f;
    for (int r = 0; r < n; r++) {
        float pr = sc[h][r] * inv_d;
        if (lane == 0 && p_out) p_out[(long)(off + r) * H_e + h] = pr;
        if (lane < dh) out_c += pr * bf(kv[(long)(off + r) * (2 * D) + D + c_off + lane]);
    }
    if (lane < dh) joined[(long)b * ldj + col0 + c_off + lane] = out_c;
}
__global__ void ent_attn_bwd(const bf16* __restrict__ kv, const float* __restrict__ q, const float* __restrict__ q0,
                             const float* __restrict__ p_saved, const float* __restrict__ grad_joined, int ldj, int col0,
                             const int* __restrict__ offsets, const int* __restrict__ counts, const int* __restrict__ totals,
                             int total_index, int B, int D, int H_e, bf16* __restrict__ d_kv, float* __restrict__ d_q) {
    __shared__ float dp[ENT_ATTN_MAX_H][ENT_ATTN_MAX_R];
    const int b = blockIdx.x, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (b >= B || h >= H_e) return;
    const int dh = D / H_e;
    const int off = offsets[b];
    int n = counts[b];
    const int total = totals[total_index];
    if (off + n > total) n = max(0, total - off);
    if (n > ENT_ATTN_MAX_R) n = ENT_ATTN_MAX_R;
    const int c_off = h * dh;
    const float qv = lane < dh ? (q[(long)b * D + c_off + lane] + q0[c_off + lane]) : 0.0f;
    const float go = lane < dh ? grad_joined[(long)b * ldj + col0 + c_off + lane] : 0.0f;
    const float scale = rsqrtf((float)dh);
    float sum_p_dp = 0.0f;
    for (int r = 0; r < n; r++) {
        float pr = p_saved[(long)(off + r) * H_e + h];
        float vr = lane < dh ? bf(kv[(long)(off + r) * (2 * D) + D + c_off + lane]) : 0.0f;
        float dot = go * vr;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if (lane == 0) dp[h][r] = dot;
        sum_p_dp += pr * dot;
    }
    __syncwarp();
    float dq_acc = 0.0f;
    for (int r = 0; r < n; r++) {
        float pr = p_saved[(long)(off + r) * H_e + h];
        float ds = pr * (dp[h][r] - sum_p_dp) * scale;
        if (lane < dh) {
            float kr = bf(kv[(long)(off + r) * (2 * D) + c_off + lane]);
            dq_acc += ds * kr;
            d_kv[(long)(off + r) * (2 * D) + c_off + lane] = tobf(ds * qv);
            d_kv[(long)(off + r) * (2 * D) + D + c_off + lane] = tobf(pr * go);
        }
    }
    if (lane < dh) d_q[(long)b * D + c_off + lane] = dq_acc;
}
/* HL-Gauss distributional critic (Farebrother et al. ICML 2024 / BoplFastPolicy): 1 warp per row, K <= 32 bins. */
__global__ void hl_gauss_expected(const float* __restrict__ logits, float* __restrict__ values, float* __restrict__ dec_out,
                                  int dec_ld, int vcol, int B, int K, float vmin, float vmax) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= B) return;
    const float w = (vmax - vmin) / (float)K;
    const float z = lane < K ? logits[(long)row * K + lane] : -1e30f;
    float mx = z;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float e = lane < K ? __expf(z - mx) : 0.0f;
    float s = e;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    float p = (lane < K && s > 0.0f) ? (e / s) : 0.0f;
    float center = vmin + ((float)lane + 0.5f) * w;
    float v = p * center;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) {
        values[row] = v;
        if (dec_out) dec_out[(long)row * dec_ld + vcol] = v;
    }
}
__global__ void hl_gauss_ce_grad(const float* __restrict__ logits, const float* __restrict__ returns,
                                 float* __restrict__ g_logits, int B, int K, float vmin, float vmax, float vf_scale) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= B) return;
    const float w = (vmax - vmin) / (float)K;
    const float sigma = 0.75f * w;
    const float inv_s2 = 1.0f / (1.4142135623730951f * sigma);
    const float z = lane < K ? logits[(long)row * K + lane] : -1e30f;
    float mx = z;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float e = lane < K ? __expf(z - mx) : 0.0f;
    float s = e;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    float p = (lane < K && s > 0.0f) ? (e / s) : 0.0f;

    float t = fminf(vmax, fmaxf(vmin, returns[row]));
    float q_raw = 0.0f;
    if (lane < K) {
        float e0 = vmin + (float)lane * w;
        float e1 = vmin + (float)(lane + 1) * w;
        float c0 = 0.5f * (1.0f + erff((e0 - t) * inv_s2));
        float c1 = 0.5f * (1.0f + erff((e1 - t) * inv_s2));
        q_raw = fmaxf(1e-7f, c1 - c0);
    }
    float qs = q_raw;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
    if (lane < K) {
        float q = q_raw / qs;
        g_logits[(long)row * K + lane] = vf_scale * (p - q);
    }
}
/* Exact Jacobian of expected value V = sum_k p_k c_k for parity harness (dL/dz_k = gv * p_k * (c_k - V)). */
__global__ void hl_gauss_val_grad(const float* __restrict__ logits, const float* __restrict__ gv,
                                  float* __restrict__ g_logits, int B, int K, float vmin, float vmax) {
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= B) return;
    const float w = (vmax - vmin) / (float)K;
    const float z = lane < K ? logits[(long)row * K + lane] : -1e30f;
    float mx = z;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    float e = lane < K ? __expf(z - mx) : 0.0f;
    float s = e;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    float p = (lane < K && s > 0.0f) ? (e / s) : 0.0f;
    float center = vmin + ((float)lane + 0.5f) * w;
    float v = p * center;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane < K) g_logits[(long)row * K + lane] = gv[row] * p * (center - v);
}
__global__ void belief_mse_grad(const float* __restrict__ pred, const float* __restrict__ target,
                                float* __restrict__ g_out, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g_out[i] = scale * (pred[i] - target[i]);
}
/* ---- LayerNorm: one warp per row, LN_ROWS rows per block, the lanes striding
 * the columns (W <= LN_MAXW), the row held in registers, the
 * two moments by warp shuffles (the one-block-per-row form spent its time in
 * __syncthreads and re-read the row three times). The forward reads the row as
 * the concatenation [x (H) | tail (P)] (the critic's zin = [y | priv]; P = 0
 * for a plain input), optionally saving it (xsave: the backward's input) and
 * writes fp32 and/or bf16 outputs (y16: the GEMM operand a separate to_bf16
 * pass produced before). The backward writes dx's first `cols` columns with
 * leading dimension ldx (the critic input LN's gradient to y is its first H
 * columns, accumulated into g_y directly) and optionally a bf16 copy. */
constexpr int LN_ROWS = 8, LN_MAXW = 1024;
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
/* The lanes stride the row in units of VEC columns (VEC = 4: float4 loads and
 * stores when every width and leading dimension is a multiple of 4, which the
 * shipped shapes are; VEC = 1: the scalar form for any other width). */
template <int VEC> struct LnVec { static constexpr int PER_LANE = LN_MAXW / (32 * VEC); };
template <int VEC> __device__ __forceinline__ void ln_load(const float* p, float* v) {
    if (VEC == 4) { float4 t = *reinterpret_cast<const float4*>(p); v[0] = t.x; v[1] = t.y; v[2] = t.z; v[3] = t.w; }
    else v[0] = *p;
}
template <int VEC> __device__ __forceinline__ void ln_store(float* p, const float* v) {
    if (VEC == 4) *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
    else *p = v[0];
}
template <int VEC> __device__ __forceinline__ void ln_store16(bf16* p, const float* v) {
    if (VEC == 4) {
        __nv_bfloat162 lo = __floats2bfloat162_rn(v[0], v[1]), hi = __floats2bfloat162_rn(v[2], v[3]);
        uint2 u; u.x = *reinterpret_cast<unsigned*>(&lo); u.y = *reinterpret_cast<unsigned*>(&hi);
        *reinterpret_cast<uint2*>(p) = u;
    } else *p = tobf(v[0]);
}
template <int VEC>
__global__ void __launch_bounds__(LN_ROWS * 32) ln_forward(const float* x, int H, const float* tail, int P, int B, float* xsave,
                                                            float* y32, bf16* y16, float* mean, float* rstd) {
    constexpr int PL = LnVec<VEC>::PER_LANE;
    int W = H + P, lane = threadIdx.x & 31;
    long row = (long)blockIdx.x * LN_ROWS + (threadIdx.x >> 5);
    if (row >= B) return;
    float v[PL][VEC];
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < PL; k++) {
        int c = (lane + k * 32) * VEC;
        if (c < H) ln_load<VEC>(x + row * H + c, v[k]);
        else if (c < W) { if (tail) ln_load<VEC>(tail + row * P + c - H, v[k]); else { for (int j = 0; j < VEC; j++) v[k][j] = 0.0f; } }
        else { for (int j = 0; j < VEC; j++) v[k][j] = 0.0f; }
        #pragma unroll
        for (int j = 0; j < VEC; j++) s += v[k][j];
    }
    float mu = warp_sum(s) / W;
    float q = 0.0f;
    #pragma unroll
    for (int k = 0; k < PL; k++) {
        int c = (lane + k * 32) * VEC;
        if (c < W) {
            #pragma unroll
            for (int j = 0; j < VEC; j++) { float d = v[k][j] - mu; q += d * d; }
        }
    }
    float r = rsqrtf(warp_sum(q) / W + LN_EPS);
    #pragma unroll
    for (int k = 0; k < PL; k++) {
        int c = (lane + k * 32) * VEC;
        if (c < W) {
            float y[VEC];
            #pragma unroll
            for (int j = 0; j < VEC; j++) y[j] = (v[k][j] - mu) * r;
            if (xsave) ln_store<VEC>(xsave + row * W + c, v[k]);
            if (y32) ln_store<VEC>(y32 + row * W + c, y);
            if (y16) ln_store16<VEC>(y16 + row * W + c, y);
        }
    }
    if (lane == 0) { mean[row] = mu; rstd[row] = r; }
}
/* dx[:, :cols] (+)= rstd * (dy - mean(dy) - xhat * mean(dy * xhat)) */
template <int VEC>
__global__ void __launch_bounds__(LN_ROWS * 32) ln_backward(const float* dy, const float* x, const float* mean, const float* rstd, int W, int B,
                                                             float* dx, int ldx, int cols, int accumulate, bf16* dx16) {
    constexpr int PL = LnVec<VEC>::PER_LANE;
    int lane = threadIdx.x & 31;
    long row = (long)blockIdx.x * LN_ROWS + (threadIdx.x >> 5);
    if (row >= B) return;
    float mu = mean[row], r = rstd[row];
    float g[PL][VEC], xh[PL][VEC];
    float s1 = 0.0f, s2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < PL; k++) {
        int c = (lane + k * 32) * VEC;
        if (c < W) {
            ln_load<VEC>(dy + row * W + c, g[k]);
            ln_load<VEC>(x + row * W + c, xh[k]);
            #pragma unroll
            for (int j = 0; j < VEC; j++) { xh[k][j] = (xh[k][j] - mu) * r; s1 += g[k][j]; s2 += g[k][j] * xh[k][j]; }
        } else {
            #pragma unroll
            for (int j = 0; j < VEC; j++) { g[k][j] = 0.0f; xh[k][j] = 0.0f; }
        }
    }
    float m1 = warp_sum(s1) / W, m2 = warp_sum(s2) / W;
    #pragma unroll
    for (int k = 0; k < PL; k++) {
        int c = (lane + k * 32) * VEC;
        if (c < cols) {
            float o[VEC];
            long i = row * ldx + c;
            if (accumulate) ln_load<VEC>(dx + i, o);
            #pragma unroll
            for (int j = 0; j < VEC; j++) { float v = r * (g[k][j] - m1 - xh[k][j] * m2); o[j] = accumulate ? o[j] + v : v; }
            ln_store<VEC>(dx + i, o);
            if (dx16) ln_store16<VEC>(dx16 + row * W + c, o);
        }
    }
}
static int ln_grid(int B, int W) {
    if (W > LN_MAXW) throw std::runtime_error("Bopl v4 LayerNorm: width " + std::to_string(W) + " is above " + std::to_string(LN_MAXW));
    return (B + LN_ROWS - 1) / LN_ROWS;
}
/* Launchers: the float4 form when the widths (and, for the backward, the
 * output's leading dimension and column count) are multiples of 4. */
static void ln_fwd(const float* x, int H, const float* tail, int P, int B, float* xsave, float* y32, bf16* y16, float* mean, float* rstd, cudaStream_t stream) {
    int grid = ln_grid(B, H + P);
    if (H % 4 == 0 && P % 4 == 0) ln_forward<4><<<grid, LN_ROWS * 32, 0, stream>>>(x, H, tail, P, B, xsave, y32, y16, mean, rstd);
    else ln_forward<1><<<grid, LN_ROWS * 32, 0, stream>>>(x, H, tail, P, B, xsave, y32, y16, mean, rstd);
}
static void ln_bwd(const float* dy, const float* x, const float* mean, const float* rstd, int W, int B, float* dx, int ldx, int cols, int accumulate, bf16* dx16, cudaStream_t stream) {
    int grid = ln_grid(B, W);
    if (W % 4 == 0 && ldx % 4 == 0 && cols % 4 == 0) ln_backward<4><<<grid, LN_ROWS * 32, 0, stream>>>(dy, x, mean, rstd, W, B, dx, ldx, cols, accumulate, dx16);
    else ln_backward<1><<<grid, LN_ROWS * 32, 0, stream>>>(dy, x, mean, rstd, W, B, dx, ldx, cols, accumulate, dx16);
}

/* ---- attention hook ------------------------------------------------------
 * Insertion point between the row MLP and the pool. A stage receives every set's packed rows and must transform
 * them in place:
 *   rows     bf16 (cap, D) row-major, the valid rows are [0, *total)
 *   sample   int (cap): the minibatch sample of each packed row; rows of one
 *            sample are contiguous, [offsets[b], offsets[b] + counts[b])
 *   offsets, counts   int (B); B samples; D channels; the CUDA stream
 * A stage that needs activations for its backward registers them through
 * reg (Allocator* acts, int cap) and receives grad rows (cap, D) bf16 in
 * backward, to be overwritten with the gradient wrt its input rows. nullptr
 * = identity (the shipped v4). */
struct SetStage {
    void (*reg)(Allocator* acts, int set, int cap, int D);
    void (*forward)(int set, bf16* rows, const int* sample, const int* offsets, const int* counts, const int* total, int B, int D, cudaStream_t stream);
    void (*backward)(int set, const bf16* rows, bf16* grad_rows, const int* sample, const int* offsets, const int* counts, const int* total, int B, int D, cudaStream_t stream);
};
static SetStage g_set_stage = {nullptr, nullptr, nullptr};
void bopl_v4_set_stage(SetStage stage) { g_set_stage = stage; }

/* ---- encoder module -------------------------------------------------------- */
struct EncWeights {
    PrecisionTensor w1[SETS], w2[SETS], embedding, flat, fusion;
    /* Native v5 optional modules (all 0 by default -> bit-exact stock v4): */
    PrecisionTensor ent_kv, ent_q, ent_q0;      /* ent_attn > 0: (2D, D), (D, flat_dim), (D,) */
    PrecisionTensor pre_ffn_in, pre_ffn_out;    /* pre_ffn > 0: (pre_ffn, H), (H, pre_ffn) */
    int hidden, D, I, flat_dim, mean_pool;
    int ent_attn, pre_ffn, geo_ext;
    int flat_in, joined_w;
    int budget[SETS];
    int full_rows;        /* BOPL4_FULL_ROWS: training capacity = every row, or full_keep rows of each sample (see enc_reg_forward) */
    int full_keep[SETS];
};
/* ---- row cache: the observation-side packing once per update ---------------
 * Every training pass resamples its minibatch (prio_replay draws segments
 * with replacement), so one pass's packing is not the next's; but the rows
 * they draw from are the slot's learner rows, fixed for the update.
 * enc_precompute packs those once per update (cache_pack: the valid rows
 * into a fixed slab of rows[s] slots per row and the counts), and the passes
 * gather from the cache instead of walking
 * the 19 KB observation rows again: counts by row, packed set rows as 16-byte
 * copies. Same source floats, same conversions, same drop order (the pass's
 * scan and cap): bit-identical to packing from the observations, 4 x (count
 * 0.42 + scatter 0.71 ms) -> 1 x plus 4 gathers per update. The flat and
 * privileged blocks are one contiguous stretch of the observation row each,
 * so the passes read them in place (pack_flat): a cached copy cost its write
 * and read back for the same gather. Filled through the bound Gather (its obs is the
 * update's slot); valid until the trainer's next enc_precompute. */
struct RowCache {
    int valid, N, T, B_total, apb, primary, n_agents;
    int* agents;          /* (n_agents) learner agent ids: the cache's row order is agent position x T + tick */
    int* agent_pos;       /* (B_total) position of an agent in agents, -1 for a non-learner */
    int* counts;          /* (SETS, N) */
    bf16* slab[SETS];     /* (N * rows[s], kpad) */
    int* ids[SETS];       /* (N * rows[s]) */
};
struct EncActs {
    Gather gather;
    RowCache cache;
    const float* saved_input;
    int B, cap[SETS];
    int nominal[SETS];      /* the budget's capacity: cap, or below it under BOPL4_FULL_ROWS (bucket granule, overflow count) */
    int keep[SETS];         /* rows kept per sample (count_rows): the set's rows, or BOPL4_FULL_ROWS's cap */
    int key_base;           /* buckets per set + 1 in the graph key */
    int act[SETS];          /* rows this pass's GEMMs / tails run over: cap, or the prepass's bucket (see enc_prepass) */
    int prepassed;          /* enc_prepass ran count_rows / scan_rows for the coming forward */
    int* host_totals;       /* pinned, mapped (SETS): the prepass's readback, written by publish_totals */
    int* host_totals_dev;   /* its device pointer */
    cudaEvent_t ready_event;   /* blocking-sync event the prepass sleeps on */
    PrecisionTensor flat_input, joined, fused, out, priv;
    FloatTensor ln_mean, ln_rstd;
    IntTensor counts, offsets, totals, overflow, ids[SETS], sample[SETS], winner[SETS];
    IntTensor w1b[SETS], w2b[SETS];                    /* bf16 weight copies ([W1 | E^T] per set, W2), 2 per int */
    IntTensor xpack[SETS], h1[SETS], h2[SETS];         /* bf16 packed rows, 2 per int */
    /* Native v5 encoder activations */
    IntTensor ent_kv_b, ent_kv_act, ent_dkv, ent_dh2_attn;  /* bf16: (2D, D), (cap2, 2D), (cap2, 2D), (cap2, D) */
    PrecisionTensor ent_q_act, ent_dq, ent_p, grad_flat_attn;
    PrecisionTensor u_ln, pre_f_pre, pre_f_act, g_u_ln, g_pre_f;
    /* training */
    PrecisionTensor grad_fused, grad_joined, grad_flat, acc;
    IntTensor dh2[SETS];
    IntTensor h2pos[SETS];       /* h2 > 0 as a bitmask (cap, D/32) for unpool_rows4 (pool_rows4); unset in rollout or when D % 128 != 0 */
    IntTensor relu_mask[SETS];   /* h1's ReLU bitmask (cap, I/32) for the DRELU epilogue; unset in rollout, at small caps, or when I % 128 != 0 */
    PrecisionTensor wgrad_w1[SETS], wgrad_w2[SETS], wgrad_embedding, wgrad_flat, wgrad_fusion;
    PrecisionTensor wgrad_ent_kv, wgrad_ent_q, wgrad_ent_q0, wgrad_pre_ffn_in, wgrad_pre_ffn_out;
};
/* (B, PRIV) of the last encoder forward on this thread, for the decoder of the
 * same policy_forward. Thread-local: the buffer threads' rollout chains and the
 * trainer's forward run concurrently (a shared global handed one thread's
 * privileged rows to another's decoder). */
static thread_local const float* g_v4_privileged = nullptr;
static thread_local int g_v4_privileged_rows = 0;
/* Native v5 training-only targets (set by pufferlib.cu right before policy_backward, cleared right after):
 * HL-Gauss distributional critic returns + vf scale, and DFBT belief aux MSE scale. */
static thread_local const float* g_v4_hl_returns = nullptr;
static thread_local float g_v4_hl_vf_scale = 0.0f;
static thread_local float g_v4_belief_scale = 0.0f;
static float bopl_v4_belief_coef() {
    static float cached = -1.0f;
    if (cached < 0.0f) {
        const char* v = std::getenv("BOPL4_BELIEF_COEF");
        cached = (v && *v) ? std::strtof(v, nullptr) : 0.25f;
    }
    return cached;
}
static IntTensor* g_v4_overflow = nullptr;        /* (2 SETS) rows past the budget, rows cut per sample, of the last training forward */
static IntTensor* g_v4_totals = nullptr;          /* (SETS) packed rows (clamped to the capacity) of the same forward */
static int g_v4_train_rows = 0;

static bf16* bfp(IntTensor& t) { return (bf16*)t.data; }

/* ---- row cache kernels (the passes' side) ---------------------------------- */
__device__ __forceinline__ long cache_row(const Gather& g, const int* agent_pos, int b) {
    int segment = b / g.T, tick = b - segment * g.T;
    return (long)agent_pos[g.idx[segment]] * g.T + tick;
}
__global__ void cache_counts(Gather g, const int* agent_pos, int B, int N, const int* counts_all, int* counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * SETS) return;
    int s = i / B, b = i - s * B;
    counts[i] = counts_all[(long)s * N + cache_row(g, agent_pos, b)];
}
/* One warp per sample: its count rows from the slab into the packed matrix at the
 * pass's offset, kpad bf16 per row as int4, rows past the capacity dropped as
 * scatter_rows drops them. */
template<int S>
__global__ void cache_copy_rows(Gather g, const int* agent_pos, int B, const int* counts, const int* offsets, int cap,
                                const bf16* slab, const int* slab_ids, bf16* packed, int* ids, int* sample) {
    const Spec sp = c_spec[S];
    int b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (b >= B) return;
    int n = counts[(long)S * B + b], dst = offsets[(long)S * B + b];
    if (dst + n > cap) n = cap - dst > 0 ? cap - dst : 0;
    long src = cache_row(g, agent_pos, b) * sp.rows;
    int v4s = sp.kpad / 8;   /* int4 per packed row */
    const int4* in = (const int4*)(slab + src * sp.kpad);
    int4* out = (int4*)(packed + (long)dst * sp.kpad);
    for (int t = lane; t < n * v4s; t += 32) out[t] = in[t];
    for (int j = lane; j < n; j += 32) { ids[dst + j] = slab_ids[src + j]; sample[dst + j] = b; }
}
/* enc_precompute's packing, one warp per cached row: each set's valid rows
 * (column 0 != 0, in row order) into the row's slab slots [r * rows[s],
 * + count) with their embedding ids, and the count. The values, conversions
 * and order of count_rows + scatter_rows over the slab offsets, in one pass
 * over the observation row: the lanes walk the (valid row, column) pairs of a set
 * flattened, so a row's loads do not wait behind the previous row's stores
 * (scatter_rows copies row after row; it ran 1.1 ms for the entity set). */
constexpr int PACK_WARPS = 8;
constexpr int CACHE_PACK_BATCH = 8;
/* Set S's valid rows of the observation row into sel (row indices in order); returns the count. */
template<int S>
__device__ __forceinline__ int cache_pack_select(const float* row, int lane, int* sel) {
    constexpr Spec sp = SPEC[S];
    static_assert(sp.rows <= 64, "two ballots per set");
    const float* base = row + sp.offset;
    bool v0 = lane < sp.rows && base[lane * sp.width] != 0.0f;
    bool v1 = lane + 32 < sp.rows && base[(lane + 32) * sp.width] != 0.0f;
    unsigned b0 = __ballot_sync(0xffffffffu, v0), b1 = __ballot_sync(0xffffffffu, v1);
    unsigned below = (1u << lane) - 1;
    if (v0) sel[__popc(b0 & below)] = lane;
    if (v1) sel[__popc(b0) + __popc(b1 & below)] = lane + 32;
    return __popc(b0) + __popc(b1);
}
/* The n selected rows into slab slots [r * rows, + n): bf16 [features | one-hot id] in kpad
 * columns, two columns per lane step, and their embedding ids. */
template<int S>
__device__ __forceinline__ void cache_pack_rows(const float* row, long r, int n, int lane, const int* sel, bf16* slab, int* ids) {
    constexpr Spec sp = SPEC[S];
    static_assert(sp.kpad % 2 == 0 && sp.width % 2 == 0 && sp.offset % 2 == 0 && STRIDE % 2 == 0, "float2 / bf16x2 steps");
    constexpr int KP2 = sp.kpad / 2;
    const float* base = row + sp.offset;
    long dst = r * sp.rows;
    __nv_bfloat162* out = (__nv_bfloat162*)(slab + dst * sp.kpad);
    // CACHE_PACK_BATCH lane steps' loads are issued before their conversions and stores
    // (the kernel is latency bound on them; the same values).
    constexpr int U = CACHE_PACK_BATCH;
    const int total = n * KP2;
    for (int i0 = lane; i0 < total; i0 += 32 * U) {
        float2 t[U]; float idv[U];
        #pragma unroll
        for (int u = 0; u < U; u++) {
            const int i = i0 + 32 * u;
            t[u] = make_float2(0.0f, 0.0f); idv[u] = 0.0f;
            if (i < total) {
                int j = i / KP2, k = (i - j * KP2) * 2;
                const float* src = base + sel[j] * sp.width;
                if (k + 1 < sp.features) t[u] = *(const float2*)(src + k);
                else {
                    if (sp.id_col >= 0) idv[u] = src[sp.id_col];
                    if (k < sp.features) t[u].x = src[k];
                }
            }
        }
        #pragma unroll
        for (int u = 0; u < U; u++) {
            const int i = i0 + 32 * u;
            if (i >= total) break;
            int j = i / KP2, k = (i - j * KP2) * 2;
            float v0, v1;
            if (k + 1 < sp.features) { v0 = t[u].x; v1 = t[u].y; }
            else {
                int id = sp.id_col >= 0 ? embedding_id(idv[u]) : -1;
                v0 = k < sp.features ? t[u].x : (sp.id_col >= 0 && k - sp.features == id) ? 1.0f : 0.0f;
                v1 = (sp.id_col >= 0 && k + 1 - sp.features == id) ? 1.0f : 0.0f;
            }
            out[i] = __halves2bfloat162(tobf(v0), tobf(v1));
        }
    }
    for (int j = lane; j < n; j += 32) ids[dst + j] = sp.id_col >= 0 ? embedding_id(base[sel[j] * sp.width + sp.id_col]) : 0;
}
struct PackSlabs { bf16* slab[SETS]; int* ids[SETS]; };
__global__ void __launch_bounds__(PACK_WARPS * 32) cache_pack(Gather g, int N, PackSlabs out, int* counts) {
    __shared__ int sel[PACK_WARPS][SETS][64];
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    long r = (long)blockIdx.x * PACK_WARPS + w;
    if (r >= N) return;
    const float* row = row_ptr(nullptr, g, (int)r);
    int n0 = cache_pack_select<0>(row, lane, sel[w][0]), n1 = cache_pack_select<1>(row, lane, sel[w][1]);
    int n2 = cache_pack_select<2>(row, lane, sel[w][2]), n3 = cache_pack_select<3>(row, lane, sel[w][3]);
    __syncwarp();
    if (lane < SETS) counts[(long)lane * N + r] = lane == 0 ? n0 : lane == 1 ? n1 : lane == 2 ? n2 : n3;
    cache_pack_rows<2>(row, r, n2, lane, sel[w][2], out.slab[2], out.ids[2]);
    cache_pack_rows<1>(row, r, n1, lane, sel[w][1], out.slab[1], out.ids[1]);
    cache_pack_rows<3>(row, r, n3, lane, sel[w][3], out.slab[3], out.ids[3]);
    cache_pack_rows<0>(row, r, n0, lane, sel[w][0], out.slab[0], out.ids[0]);
}
static void* cache_alloc(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes ? bytes : 16) != cudaSuccess) throw std::runtime_error("Bopl v4: row cache allocation failed (" + std::to_string(bytes >> 20) + " MB)");
    return p;
}
/* Pack the update's learner rows (agents with agent % apb < primary, all T
 * ticks) into the cache from the bound Gather's observations. Eager, never
 * under capture; the pass kernels bake the cache pointers into the graphs, so
 * the buffers are allocated once and the shape may not change afterwards. */
static void enc_precompute(void* activations, int apb, int primary, cudaStream_t stream) {
    auto* a = (EncActs*)activations; RowCache& c = a->cache; const Gather& g = a->gather;
    if (!g.obs) throw std::runtime_error("Bopl v4: the row cache needs a bound observation gather");
    if (c.N == 0) {
        std::vector<int> agents, pos(g.B_total, -1);
        for (int agent = 0; agent < g.B_total; agent++)
            if (agent % apb < primary) { pos[agent] = (int)agents.size(); agents.push_back(agent); }
        c.n_agents = (int)agents.size(); c.T = g.T; c.B_total = g.B_total; c.apb = apb; c.primary = primary;
        c.N = c.n_agents * g.T;
        if (c.N == 0) throw std::runtime_error("Bopl v4: the row cache has no learner rows");
        c.agents = (int*)cache_alloc(agents.size() * sizeof(int));
        c.agent_pos = (int*)cache_alloc(pos.size() * sizeof(int));
        c.counts = (int*)cache_alloc((size_t)SETS * c.N * sizeof(int));
        long bytes = 0;
        for (int s = 0; s < SETS; s++) {
            size_t slots = (size_t)c.N * SPEC[s].rows;
            c.slab[s] = (bf16*)cache_alloc(slots * SPEC[s].kpad * sizeof(bf16));
            c.ids[s] = (int*)cache_alloc(slots * sizeof(int));
            bytes += slots * (SPEC[s].kpad * sizeof(bf16) + sizeof(int));
        }
        if (cudaMemcpy(c.agents, agents.data(), agents.size() * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess
            || cudaMemcpy(c.agent_pos, pos.data(), pos.size() * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("Bopl v4: row cache upload failed");
        if (env_int("BOPL_V4_MEMLOG", 0)) fprintf(stderr, "bopl v4 memory: row cache N=%d %.1f MB\n", c.N, bytes / 1048576.0);
    } else if (c.T != g.T || c.B_total != g.B_total || c.apb != apb || c.primary != primary) {
        /* Another shape (the check harness's cases; the trainer's is fixed): drop
         * and reallocate. Graphs captured on the old buffers are stale. */
        for (void* p : {(void*)c.agents, (void*)c.agent_pos, (void*)c.counts}) cudaFree(p);
        for (int s = 0; s < SETS; s++) { cudaFree(c.slab[s]); cudaFree(c.ids[s]); }
        c = RowCache{};
        enc_precompute(activations, apb, primary, stream);
        return;
    }
    Gather all{g.obs, c.agents, g.T, g.B_total};
    int N = c.N;
    PackSlabs slabs{{c.slab[0], c.slab[1], c.slab[2], c.slab[3]}, {c.ids[0], c.ids[1], c.ids[2], c.ids[3]}};
    cache_pack<<<(N + PACK_WARPS - 1) / PACK_WARPS, PACK_WARPS * 32, 0, stream>>>(all, N, slabs, c.counts);
    c.valid = 1;
}

/* ---- active rows ------------------------------------------------------------
 * The set GEMMs' M is baked into the captured train graph, but a batch packs
 * far fewer rows than the capacity (the budget sizes the buffers for the
 * worst batch; the bench workload needs 2 / 6 / 11 / 2 rows per sample against
 * 6 / 12 / 20 / 8), so most of the set MLP work was on the zero tail. The
 * trainer calls enc_prepass before the graph launch / capture: it runs
 * count_rows + scan_rows on the stream, reads the totals back (one host
 * sync) and rounds each set's total up to a granule (cap / ACTIVE_BUCKETS,
 * a TILE multiple) -> act[s]; the pass's GEMMs, tails and masks run over
 * act[s] rows and the bucket tuple is the trainer's graph key (one captured
 * graph per tuple seen). Rows [total, act) are zero as before, rows
 * [act, cap) are never touched; the drop semantics (scatter's cap) are
 * unchanged. The GEMM shapes change with the bucket (tile order, split-K),
 * so fp32 sums reassociate: the check_v4 class, not bit-identical.
 * BOPL4_ACTIVE_ROWS=0 restores the fixed capacity. */
constexpr int ACTIVE_BUCKETS = 16;
static int active_granule(int cap) { int g = (cap / ACTIVE_BUCKETS + TILE - 1) / TILE * TILE; return g < TILE ? TILE : g; }
__global__ void publish_totals(const int* totals, int* host) { if (threadIdx.x < SETS) host[threadIdx.x] = totals[threadIdx.x]; }
static void count_and_scan(EncActs* a, PrecisionTensor input, cudaStream_t stream) {
    int B = a->B;
    if (a->cache.valid) cache_counts<<<grid_size(B * SETS), BLOCK_SIZE, 0, stream>>>(a->gather, a->cache.agent_pos, B, a->cache.N, a->cache.counts, a->counts.data);
    else count_rows<<<grid_size(B * SETS), BLOCK_SIZE, 0, stream>>>(input.data, a->gather, B, a->counts.data);
    scan_rows<<<SETS, 1024, 0, stream>>>(a->counts.data, B, make_int4(a->cap[0], a->cap[1], a->cap[2], a->cap[3]),
                                         make_int4(a->nominal[0], a->nominal[1], a->nominal[2], a->nominal[3]),
                                         make_int4(a->keep[0], a->keep[1], a->keep[2], a->keep[3]),
                                         a->offsets.data, a->totals.data, a->overflow.data);
}
/* Returns the graph key (>= 1) of the coming forward. A forward without a
 * prepass (the harness) runs at act = cap with count / scan inside it. Not
 * for use under capture. */
static int enc_prepass(void* activations, PrecisionTensor input, cudaStream_t stream) {
    auto* a = (EncActs*)activations;
    if (!a->host_totals) {
        if (cudaHostAlloc((void**)&a->host_totals, SETS * sizeof(int), cudaHostAllocMapped) != cudaSuccess
            || cudaHostGetDevicePointer((void**)&a->host_totals_dev, a->host_totals, 0) != cudaSuccess)
            throw std::runtime_error("Bopl v4: pinned totals allocation failed");
    }
    count_and_scan(a, input, stream);
    /* The readback waits behind the previous pass's graph (~25 ms): a kernel
     * writes the totals into mapped host memory (a cudaMemcpyAsync queued that
     * long on the copy engine stalled the buffer streams' action copies behind
     * it: rollout 0.089 -> 0.125 s) and the thread sleeps on a blocking event,
     * as the trainer does between updates. */
    if (!a->ready_event && cudaEventCreateWithFlags(&a->ready_event, cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess)
        throw std::runtime_error("Bopl v4: prepass event creation failed");
    publish_totals<<<1, 32, 0, stream>>>(a->totals.data, a->host_totals_dev);
    if (cudaEventRecord(a->ready_event, stream) != cudaSuccess || cudaEventSynchronize(a->ready_event) != cudaSuccess)
        throw std::runtime_error("Bopl v4: prepass readback failed");
    /* Under BOPL4_FULL_ROWS the granule and the ceiling of a batch within the
     * budget stay the budget's (the same GEMM shapes, so bit-identical to the
     * budgeted capacity); only a batch past it runs over more buckets. */
    int key = 0;
    for (int s = 0; s < SETS; s++) {
        int total = a->host_totals[s];
        int g = active_granule(a->nominal[s]), act = (total + g - 1) / g * g;
        int ceiling = total <= a->nominal[s] ? a->nominal[s] : a->cap[s];
        if (act < g) act = g;
        if (act > ceiling) act = ceiling;
        a->act[s] = act;
        key = key * a->key_base + (act + g - 1) / g;
    }
    a->prepassed = 1;
    return key + 1;
}

/* Every custom launch in the encoder is checked once per pass: a kernel
 * whose launch fails (invalid device function, resources) otherwise skips
 * its work silently and the pass keeps going on stale activations (the
 * fused set kernels of 698cd3d7 ran zero times). One host call
 * per forward / backward; never under the trainer's graph capture failing. */
static void launch_check(const char* what) {
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("Bopl v4 ") + what + ": " + cudaGetErrorString(e));
}
static PrecisionTensor enc_forward(void* weights, void* activations, PrecisionTensor input, cudaStream_t stream) {
    auto* w = (EncWeights*)weights; auto* a = (EncActs*)activations;
    int B = a->B, H = w->hidden, D = w->D, I = w->I, FD = w->flat_dim, FI = w->flat_in, LDJ = w->joined_w;
    a->saved_input = input.data;
    /* bf16 weights */
    for (int s = 0; s < SETS; s++) {
        pack_w1<<<grid_size(I * SPEC[s].kpad), BLOCK_SIZE, 0, stream>>>(w->w1[s].data, SPEC[s].features, SPEC[s].id_col >= 0 ? w->embedding.data : nullptr, bfp(a->w1b[s]), I, SPEC[s].kpad);
        to_bf16<<<grid_size(D * I), BLOCK_SIZE, 0, stream>>>(w->w2[s].data, bfp(a->w2b[s]), D * I);
    }
    if (w->ent_attn) to_bf16<<<grid_size(2 * D * D), BLOCK_SIZE, 0, stream>>>(w->ent_kv.data, bfp(a->ent_kv_b), 2 * D * D);
    /* flat block (+ optional 24-float geo_ext) and privileged block */
    const RowCache& c = a->cache;
    pack_flat<<<grid_size(B * (FI + PRIV) / 4), BLOCK_SIZE, 0, stream>>>(input.data, a->gather, B, w->geo_ext, (float4*)a->flat_input.data, (float4*)a->priv.data);
    g_v4_privileged = a->priv.data; g_v4_privileged_rows = B;
    prof_mark("enc.pack_flat", stream);
    /* joined[:, :FD] = ReLU(flat_input W_flat^T): the ReLU in the epilogue, written at the joined stride */
    lt_gemm32(false, true, B, FD, FI, a->flat_input.data, FI, w->flat.data, FI, nullptr, a->joined.data, LDJ, CUBLASLT_EPILOGUE_RELU, stream);
    prof_mark("enc.flat_gemm", stream);
    /* sets */
    if (!a->prepassed) { count_and_scan(a, input, stream); for (int s = 0; s < SETS; s++) a->act[s] = a->cap[s]; }
    a->prepassed = 0;
    if (c.valid) {
        cache_copy_rows<0><<<grid_size(B * 32), BLOCK_SIZE, 0, stream>>>(a->gather, c.agent_pos, B, a->counts.data, a->offsets.data, a->cap[0], c.slab[0], c.ids[0], bfp(a->xpack[0]), a->ids[0].data, a->sample[0].data);
        cache_copy_rows<1><<<grid_size(B * 32), BLOCK_SIZE, 0, stream>>>(a->gather, c.agent_pos, B, a->counts.data, a->offsets.data, a->cap[1], c.slab[1], c.ids[1], bfp(a->xpack[1]), a->ids[1].data, a->sample[1].data);
        cache_copy_rows<2><<<grid_size(B * 32), BLOCK_SIZE, 0, stream>>>(a->gather, c.agent_pos, B, a->counts.data, a->offsets.data, a->cap[2], c.slab[2], c.ids[2], bfp(a->xpack[2]), a->ids[2].data, a->sample[2].data);
        cache_copy_rows<3><<<grid_size(B * 32), BLOCK_SIZE, 0, stream>>>(a->gather, c.agent_pos, B, a->counts.data, a->offsets.data, a->cap[3], c.slab[3], c.ids[3], bfp(a->xpack[3]), a->ids[3].data, a->sample[3].data);
    } else {
        scatter_rows<0><<<grid_size(B * 32), BLOCK_SIZE, 0, stream>>>(input.data, a->gather, B, a->offsets.data, a->counts.data, a->cap[0], bfp(a->xpack[0]), a->ids[0].data, a->sample[0].data);
        scatter_rows<1><<<grid_size(B * 32), BLOCK_SIZE, 0, stream>>>(input.data, a->gather, B, a->offsets.data, a->counts.data, a->cap[1], bfp(a->xpack[1]), a->ids[1].data, a->sample[1].data);
        scatter_rows<2><<<grid_size(B * 32), BLOCK_SIZE, 0, stream>>>(input.data, a->gather, B, a->offsets.data, a->counts.data, a->cap[2], bfp(a->xpack[2]), a->ids[2].data, a->sample[2].data);
        scatter_rows<3><<<grid_size(B * 32), BLOCK_SIZE, 0, stream>>>(input.data, a->gather, B, a->offsets.data, a->counts.data, a->cap[3], bfp(a->xpack[3]), a->ids[3].data, a->sample[3].data);
    }
    prof_mark("enc.count_scan_scatter", stream);
    for (int s = 0; s < SETS; s++) {
        const int* total = a->totals.data + s;
        int K = SPEC[s].kpad, act = a->act[s];
        const bool need_h2 = (s == 2 && w->ent_attn > 0);
        /* the backward's DRELU bitmask when registered (training) and the pass is wide enough for RELU_AUX to round like RELU */
        void* mask = act >= LT_AUX_MIN_ROWS ? a->relu_mask[s].data : nullptr;
        /* h1, h2 and the pools in one kernel when training (h2pos registered, no stage hooks, no bitmask to write; writes h2_out for ent_attn too) */
        if (a->h2pos[s].data && !mask && !g_set_stage.forward && !g_set_stage.backward && set_mlp_pool_ok(K, D, I, LDJ, FD + s * 2 * D)) {
            zero_tail<<<256, BLOCK_SIZE, 0, stream>>>(bfp(a->xpack[s]), K, bfp(a->h1[s]), I, a->totals.data, s, act);
            set_mlp_pool(K, bfp(a->xpack[s]), bfp(a->w1b[s]), bfp(a->w2b[s]), bfp(a->h1[s]), a->offsets.data + (long)s * B, a->counts.data + (long)s * B, s,
                         a->totals.data, a->joined.data, LDJ, FD + s * 2 * D, (signed char*)a->winner[s].data, w->mean_pool, B, (uint4*)a->h2pos[s].data,
                         need_h2 ? bfp(a->h2[s]) : nullptr, stream);
        } else {
            /* h1 = ReLU([X | 1_id] [W1 | E^T]^T) = ReLU(W1 x + E[id]) over the active rows */
            zero_tail<<<256, BLOCK_SIZE, 0, stream>>>(bfp(a->xpack[s]), K, nullptr, 0, a->totals.data, s, act);
            lt_gemm(false, true, act, I, K, bfp(a->xpack[s]), K, bfp(a->w1b[s]), K, nullptr, bfp(a->h1[s]), I, true,
                    mask ? CUBLASLT_EPILOGUE_RELU_AUX : CUBLASLT_EPILOGUE_RELU, stream, mask);
            /* h2 = ReLU(h1 W2^T); W2 stored (D, I) */
            lt_gemm(false, true, act, D, I, bfp(a->h1[s]), I, bfp(a->w2b[s]), I, nullptr, bfp(a->h2[s]), D, true, CUBLASLT_EPILOGUE_RELU, stream);
            if (g_set_stage.forward)
                g_set_stage.forward(s, bfp(a->h2[s]), a->sample[s].data, a->offsets.data + (long)s * B, a->counts.data + (long)s * B, total, B, D, stream);
            if (pool4_ok(D, LDJ, FD + s * 2 * D))
                pool_rows4<<<pool4_grid(D, B), POOL_THREADS, 0, stream>>>(bfp(a->h2[s]), D, a->offsets.data + (long)s * B, a->counts.data + (long)s * B, s,
                                                                         a->totals.data, a->joined.data, LDJ, FD + s * 2 * D, (signed char*)a->winner[s].data, w->mean_pool, B,
                                                                         (uint4*)a->h2pos[s].data);
            else
                pool_rows<<<B, D, 0, stream>>>(bfp(a->h2[s]), D, a->offsets.data + (long)s * B, a->counts.data + (long)s * B, a->cap[s], s,
                                               a->totals.data, a->joined.data, LDJ, FD + s * 2 * D, (signed char*)a->winner[s].data, w->mean_pool);
        }
        if (need_h2) {
            /* 4-head context-conditioned gated entity attention into joined[:, FD + 8*D : FD + 9*D] */
            zero_tail<<<256, BLOCK_SIZE, 0, stream>>>(bfp(a->h2[2]), D, nullptr, 0, a->totals.data, 2, act);
            lt_gemm(false, true, act, 2 * D, D, bfp(a->h2[2]), D, bfp(a->ent_kv_b), D, nullptr, bfp(a->ent_kv_act), 2 * D, true, CUBLASLT_EPILOGUE_DEFAULT, stream);
            lt_gemm32(false, true, B, D, FD, a->joined.data, LDJ, w->ent_q.data, FD, nullptr, a->ent_q_act.data, D, CUBLASLT_EPILOGUE_DEFAULT, stream);
            ent_attn_fwd<<<B, w->ent_attn * 32, 0, stream>>>(bfp(a->ent_kv_act), a->ent_q_act.data, w->ent_q0.data,
                a->offsets.data + 2L * B, a->counts.data + 2L * B, a->totals.data, 2, B, D, w->ent_attn,
                a->joined.data, LDJ, FD + SETS * 2 * D, a->ent_p.data);
        }
        prof_mark("enc.set_mlp_pool", stream);
    }
    puf_mm(&a->joined, &w->fusion, &a->fused, stream);
    if (w->pre_ffn) {
        int PF = w->pre_ffn;
        ln_fwd(a->fused.data, H, nullptr, 0, B, nullptr, a->u_ln.data, nullptr, a->ln_mean.data, a->ln_rstd.data, stream);
        lt_gemm32(false, true, B, PF, H, a->u_ln.data, H, w->pre_ffn_in.data, H, nullptr, a->pre_f_pre.data, PF, CUBLASLT_EPILOGUE_DEFAULT, stream);
        silu_fwd<<<grid_size(B * PF), BLOCK_SIZE, 0, stream>>>(a->pre_f_pre.data, a->pre_f_act.data, B * PF);
        lt_gemm32(false, true, B, H, PF, a->pre_f_act.data, PF, w->pre_ffn_out.data, PF, a->u_ln.data, a->out.data, H, CUBLASLT_EPILOGUE_DEFAULT, stream);
    } else {
        ln_fwd(a->fused.data, H, nullptr, 0, B, nullptr, a->out.data, nullptr, a->ln_mean.data, a->ln_rstd.data, stream);
    }
    prof_mark("enc.fusion_ln", stream);
    launch_check("encoder forward launch");
    return a->out;
}

static void enc_backward(void* weights, void* activations, PrecisionTensor grad, cudaStream_t stream) {
    auto* w = (EncWeights*)weights; auto* a = (EncActs*)activations;
    int B = a->B, H = w->hidden, D = w->D, I = w->I, FD = w->flat_dim, LDJ = w->joined_w;
    if (w->pre_ffn) {
        int PF = w->pre_ffn;
        puf_mm_tn(&grad, &a->pre_f_act, &a->wgrad_pre_ffn_out, stream);
        puf_mm_nn(&grad, &w->pre_ffn_out, &a->g_pre_f, stream);
        silu_bwd_inplace<<<grid_size(B * PF), BLOCK_SIZE, 0, stream>>>(a->g_pre_f.data, a->pre_f_pre.data, B * PF);
        puf_mm_tn(&a->g_pre_f, &a->u_ln, &a->wgrad_pre_ffn_in, stream);
        lt_gemm32(false, false, B, H, PF, a->g_pre_f.data, PF, w->pre_ffn_in.data, H, grad.data, a->g_u_ln.data, H, CUBLASLT_EPILOGUE_DEFAULT, stream);
        ln_bwd(a->g_u_ln.data, a->fused.data, a->ln_mean.data, a->ln_rstd.data, H, B, a->grad_fused.data, H, H, 0, nullptr, stream);
    } else {
        ln_bwd(grad.data, a->fused.data, a->ln_mean.data, a->ln_rstd.data, H, B, a->grad_fused.data, H, H, 0, nullptr, stream);
    }
    puf_mm_tn(&a->grad_fused, &a->joined, &a->wgrad_fusion, stream);
    puf_mm_nn(&a->grad_fused, &w->fusion, &a->grad_joined, stream);
    if (ew4_ok(FD, LDJ, LDJ, a->grad_joined.data, a->joined.data, a->grad_flat.data))
        relu_grad_from4<<<grid_size(B * FD / 4), BLOCK_SIZE, 0, stream>>>(a->grad_joined.data, LDJ, a->joined.data, LDJ, a->grad_flat.data, B, FD);
    else relu_grad_from<<<grid_size(B * FD), BLOCK_SIZE, 0, stream>>>(a->grad_joined.data, LDJ, a->joined.data, LDJ, a->grad_flat.data, B, FD);
    if (w->ent_attn) {
        int act2 = a->act[2];
        ent_attn_bwd<<<B, w->ent_attn * 32, 0, stream>>>(bfp(a->ent_kv_act), a->ent_q_act.data, w->ent_q0.data,
            a->ent_p.data, a->grad_joined.data, LDJ, FD + SETS * 2 * D,
            a->offsets.data + 2L * B, a->counts.data + 2L * B, a->totals.data, 2, B, D, w->ent_attn,
            bfp(a->ent_dkv), a->ent_dq.data);
        zero_tail<<<256, BLOCK_SIZE, 0, stream>>>(bfp(a->ent_dkv), 2 * D, nullptr, 0, a->totals.data, 2, act2);
        lt_gemm(true, false, 2 * D, D, act2, bfp(a->ent_dkv), 2 * D, bfp(a->h2[2]), D, nullptr, a->wgrad_ent_kv.data, D, false, CUBLASLT_EPILOGUE_DEFAULT, stream);
        lt_gemm(false, false, act2, D, 2 * D, bfp(a->ent_dkv), 2 * D, bfp(a->ent_kv_b), D, nullptr, bfp(a->ent_dh2_attn), D, true, CUBLASLT_EPILOGUE_DEFAULT, stream);
        lt_gemm32(true, false, D, FD, B, a->ent_dq.data, D, a->joined.data, LDJ, nullptr, a->wgrad_ent_q.data, FD, CUBLASLT_EPILOGUE_DEFAULT, stream);
        reduce_cols_sum<<<D, 256, 0, stream>>>(a->ent_dq.data, a->wgrad_ent_q0.data, B, D);
        lt_gemm32(false, false, B, FD, D, a->ent_dq.data, D, w->ent_q.data, FD, nullptr, a->grad_flat_attn.data, FD, CUBLASLT_EPILOGUE_DEFAULT, stream);
        add_relu_grad_from<<<grid_size(B * FD), BLOCK_SIZE, 0, stream>>>(a->grad_flat.data, a->grad_flat_attn.data, a->joined.data, LDJ, B, FD);
    }
    puf_mm_tn(&a->grad_flat, &a->flat_input, &a->wgrad_flat, stream);
    prof_mark("bwd.enc.fusion_flat", stream);
    for (int s = SETS - 1; s >= 0; s--) {
        const int* total = a->totals.data + s;
        int K = SPEC[s].kpad, act = a->act[s];
        const bool has_ent_attn = (s == 2 && w->ent_attn > 0);
        void* mask = act >= LT_AUX_MIN_ROWS ? a->relu_mask[s].data : nullptr;   /* as the forward decided */
        bf16* dh1 = bfp(a->h2[s]);   /* written over h2 (no longer needed) */
        if (a->h2pos[s].data && !mask && !g_set_stage.forward && !g_set_stage.backward && h2_pool_ok(D, I, LDJ, FD + s * 2 * D)) {
            /* dh2 and dh1 = (dh2 W2) * ReLU'(h1) in one kernel, the tails zeroed; dW2 from dh2 below */
            unpool_dh1_rows<<<2 * stream_sms(stream), H2P_WARPS * 32, 0, stream>>>(a->grad_joined.data, LDJ, FD + s * 2 * D,
                (const signed char*)a->winner[s].data, w->mean_pool, a->offsets.data + (long)s * B, a->counts.data + (long)s * B, s, a->totals.data,
                (const uint4*)a->h2pos[s].data, bfp(a->w2b[s]), bfp(a->h1[s]), bfp(a->dh2[s]), dh1, B,
                has_ent_attn ? bfp(a->ent_dh2_attn) : nullptr);
            zero_tail<<<256, BLOCK_SIZE, 0, stream>>>(bfp(a->dh2[s]), D, dh1, I, a->totals.data, s, act);
            prof_mark("bwd.enc.unpool_dh1", stream);
            lt_gemm(true, false, D, I, act, bfp(a->dh2[s]), D, bfp(a->h1[s]), I, nullptr, a->wgrad_w2[s].data, I, false, CUBLASLT_EPILOGUE_DEFAULT, stream);
            prof_mark("bwd.enc.dW2", stream);
        } else {
            if (pool4_ok(D, LDJ, FD + s * 2 * D))
                unpool_rows4<<<pool4_grid(D, B), POOL_THREADS, 0, stream>>>(bfp(a->h2[s]), bfp(a->dh2[s]), D, a->offsets.data + (long)s * B, a->counts.data + (long)s * B,
                                                                           a->totals.data, s, a->grad_joined.data, LDJ, FD + s * 2 * D, (signed char*)a->winner[s].data, w->mean_pool, B,
                                                                           (const uint4*)a->h2pos[s].data);
            else
                unpool_rows<<<B, D, 0, stream>>>(bfp(a->h2[s]), bfp(a->dh2[s]), D, a->offsets.data + (long)s * B, a->counts.data + (long)s * B,
                                                 a->totals.data, s, a->grad_joined.data, LDJ, FD + s * 2 * D, (signed char*)a->winner[s].data, w->mean_pool);
            zero_tail<<<256, BLOCK_SIZE, 0, stream>>>(bfp(a->dh2[s]), D, nullptr, 0, a->totals.data, s, act);
            if (has_ent_attn)
                add_masked_bf16<<<grid_long((long)act * D), BLOCK_SIZE, 0, stream>>>(bfp(a->dh2[2]), bfp(a->ent_dh2_attn), bfp(a->h2[2]), (long)act * D);
            if (g_set_stage.backward)
                g_set_stage.backward(s, bfp(a->h2[s]), bfp(a->dh2[s]), a->sample[s].data, a->offsets.data + (long)s * B, a->counts.data + (long)s * B, total, B, D, stream);
            prof_mark("bwd.enc.unpool", stream);
            /* dW2 (D, I) = dh2^T h1 over the active rows (zero rows past the count) */
            lt_gemm(true, false, D, I, act, bfp(a->dh2[s]), D, bfp(a->h1[s]), I, nullptr, a->wgrad_w2[s].data, I, false, CUBLASLT_EPILOGUE_DEFAULT, stream);
            prof_mark("bwd.enc.dW2", stream);
            /* dh1 = (dh2 W2) * ReLU'(h1) */
            lt_gemm(false, false, act, I, D, bfp(a->dh2[s]), D, bfp(a->w2b[s]), I, nullptr, dh1, I, true,
                    mask ? CUBLASLT_EPILOGUE_DRELU : CUBLASLT_EPILOGUE_DEFAULT, stream, mask);
            if (!mask && ((long)act * I) % 8 == 0) mask_rows8<<<grid_long((long)act * I / 8), BLOCK_SIZE, 0, stream>>>(dh1, bfp(a->h1[s]), (long)act * I / 8);
            else if (!mask) mask_rows<<<grid_long((long)act * I), BLOCK_SIZE, 0, stream>>>(dh1, bfp(a->h1[s]), (long)act * I);
            prof_mark("bwd.enc.dh1", stream);
        }
        /* dW1 (I, K) = dh1^T X into the scratch, then keep the first `features` of the padded K */
        lt_gemm(true, false, I, K, act, dh1, I, bfp(a->xpack[s]), K, nullptr, a->acc.data, K, false, CUBLASLT_EPILOGUE_DEFAULT, stream);
        reduce_partials<<<grid_size(I * SPEC[s].features), BLOCK_SIZE, 0, stream>>>(a->acc.data, 1, 0, I, K, SPEC[s].features, a->wgrad_w1[s].data, 0);
        prof_mark("bwd.enc.dW1", stream);
        if (SPEC[s].id_col >= 0) {   /* the embedding gradient: dW1's one-hot columns; entity set first (s=2), slot adds */
            embed_grad_from_w1<<<grid_size(IDS * I), BLOCK_SIZE, 0, stream>>>(a->acc.data, K, SPEC[s].features, I, a->wgrad_embedding.data, s != 2);
            prof_mark("bwd.enc.embedding", stream);
        }
    }
    launch_check("encoder backward launch");
}

static void enc_init(void* weights, ulong* seed, cudaStream_t stream) {
    auto* w = (EncWeights*)weights;
    for (int s = 0; s < SETS; s++) { puf_kaiming_init(&w->w1[s], std::sqrt(2.0f), (*seed)++, stream); puf_kaiming_init(&w->w2[s], std::sqrt(2.0f), (*seed)++, stream); }
    puf_kaiming_init(&w->embedding, 1.0f, (*seed)++, stream);
    puf_kaiming_init(&w->flat, std::sqrt(2.0f), (*seed)++, stream);
    if (w->ent_attn) {
        puf_kaiming_init(&w->ent_kv, 1.0f, (*seed)++, stream);
        puf_kaiming_init(&w->ent_q, 1.0f, (*seed)++, stream);
        cudaMemsetAsync(w->ent_q0.data, 0, (size_t)w->D * sizeof(float), stream);
    }
    puf_kaiming_init(&w->fusion, 1.0f, (*seed)++, stream);
    if (w->pre_ffn) {
        puf_kaiming_init(&w->pre_ffn_in, std::sqrt(2.0f), (*seed)++, stream);
        puf_kaiming_init(&w->pre_ffn_out, 0.1f, (*seed)++, stream);
    }
}
/* save_weights dumps the allocator's total_elems floats back to back while the
 * device offsets are 16-byte aligned: every tensor must be a multiple of 4
 * floats for the file and the device to agree (eval/layout.py aligned). */
static void reg_aligned(Allocator* alloc, PrecisionTensor* t) {
    if (numel(t->shape) % 4) throw std::runtime_error("Bopl v4: a weight tensor of " + std::to_string(numel(t->shape)) + " floats is not 16-byte aligned");
    alloc_register(alloc, t);
}
static void enc_reg_params(void* weights, Allocator* alloc) {
    auto* w = (EncWeights*)weights; int H = w->hidden, D = w->D, I = w->I;
    for (int s = 0; s < SETS; s++) {
        w->w1[s] = {.shape = {I, SPEC[s].features}}; reg_aligned(alloc, &w->w1[s]);
        w->w2[s] = {.shape = {D, I}}; reg_aligned(alloc, &w->w2[s]);
    }
    w->embedding = {.shape = {IDS, I}}; reg_aligned(alloc, &w->embedding);
    w->flat = {.shape = {w->flat_dim, w->flat_in}}; reg_aligned(alloc, &w->flat);
    if (w->ent_attn) {
        w->ent_kv = {.shape = {2 * D, D}}; reg_aligned(alloc, &w->ent_kv);
        w->ent_q = {.shape = {D, w->flat_dim}}; reg_aligned(alloc, &w->ent_q);
        w->ent_q0 = {.shape = {D}}; reg_aligned(alloc, &w->ent_q0);   /* 1-D vector */
    }
    w->fusion = {.shape = {H, w->joined_w}}; reg_aligned(alloc, &w->fusion);
    if (w->pre_ffn) {
        w->pre_ffn_in = {.shape = {w->pre_ffn, H}}; reg_aligned(alloc, &w->pre_ffn_in);
        w->pre_ffn_out = {.shape = {H, w->pre_ffn}}; reg_aligned(alloc, &w->pre_ffn_out);
    }
}
static void enc_reg_forward(EncWeights* w, EncActs* a, Allocator* alloc, int B, bool full) {
    int H = w->hidden, D = w->D, I = w->I, FI = w->flat_in, JW = w->joined_w;
    a->B = B; a->gather = Gather{};
    a->flat_input = {.shape = {B, FI}};
    a->joined = {.shape = {B, JW}}; a->fused = {.shape = {B, H}}; a->out = {.shape = {B, H}};
    a->priv = {.shape = {B, PRIV}};
    for (auto* t : {&a->flat_input, &a->joined, &a->fused, &a->out, &a->priv}) alloc_register(alloc, t);
    a->ln_mean = {.shape = {B}}; a->ln_rstd = {.shape = {B}};
    alloc_register(alloc, &a->ln_mean); alloc_register(alloc, &a->ln_rstd);
    if (w->pre_ffn) {
        a->u_ln = {.shape = {B, H}}; a->pre_f_pre = {.shape = {B, w->pre_ffn}}; a->pre_f_act = {.shape = {B, w->pre_ffn}};
        for (auto* t : {&a->u_ln, &a->pre_f_pre, &a->pre_f_act}) alloc_register(alloc, t);
    }
    a->counts = {.shape = {SETS, B}}; a->offsets = {.shape = {SETS, B}}; a->totals = {.shape = {SETS}}; a->overflow = {.shape = {2 * SETS}};
    for (auto* t : {&a->counts, &a->offsets, &a->totals, &a->overflow}) alloc_register(alloc, t);
    a->key_base = ACTIVE_BUCKETS + 1;
    for (int s = 0; s < SETS; s++) {
        a->keep[s] = full ? w->full_keep[s] : SPEC[s].rows;
        int all = (B * a->keep[s] + TILE - 1) / TILE * TILE;
        int nominal = (B * w->budget[s] + TILE - 1) / TILE * TILE;
        if (nominal > (B * SPEC[s].rows + TILE - 1) / TILE * TILE) nominal = (B * SPEC[s].rows + TILE - 1) / TILE * TILE;
        if (nominal > all) nominal = all;
        int cap = full ? all : nominal;
        a->nominal[s] = nominal;
        a->cap[s] = a->act[s] = cap;
        int buckets = (cap + active_granule(nominal) - 1) / active_granule(nominal);
        if (buckets + 1 > a->key_base) a->key_base = buckets + 1;
        a->ids[s] = {.shape = {cap}}; a->sample[s] = {.shape = {cap}}; a->winner[s] = {.shape = {B, (D + 3) / 4}};   /* int8 (B, D) */
        a->w1b[s] = {.shape = {I, SPEC[s].kpad / 2}}; a->w2b[s] = {.shape = {D, I / 2}};
        a->xpack[s] = {.shape = {cap, SPEC[s].kpad / 2}}; a->h1[s] = {.shape = {cap, I / 2}}; a->h2[s] = {.shape = {cap, D / 2}};
        for (auto* t : {&a->ids[s], &a->sample[s], &a->winner[s], &a->w1b[s], &a->w2b[s], &a->xpack[s], &a->h1[s], &a->h2[s]}) alloc_register(alloc, t);
        if (g_set_stage.reg) g_set_stage.reg(alloc, s, cap, D);
    }
    if (w->ent_attn) {
        int cap2 = a->cap[2];
        a->ent_kv_b = {.shape = {2 * D, D / 2}};
        a->ent_kv_act = {.shape = {cap2, D}};  /* bf16 (cap2, 2*D) */
        a->ent_q_act = {.shape = {B, D}};
        a->ent_p = {.shape = {cap2, w->ent_attn}};
        alloc_register(alloc, &a->ent_kv_b); alloc_register(alloc, &a->ent_kv_act);
        alloc_register(alloc, &a->ent_q_act); alloc_register(alloc, &a->ent_p);
    }
}
/* BOPL_V4_MEMLOG=1: print what each registration adds to the activation allocator. */
static void memlog(const char* what, int B, const Allocator* alloc, long before) {
    static int on = -1;
    if (on < 0) { const char* f = getenv("BOPL_V4_MEMLOG"); on = f && atoi(f) ? 1 : 0; }
    if (on) fprintf(stderr, "bopl v4 memory: %s B=%d %.1f MB (%.1f KB/row)\n", what, B, (alloc->total_elems - before) * 4.0 / 1048576, (alloc->total_elems - before) * 4.0 / 1024 / B);
}
static void enc_reg_rollout(void* weights, void* activations, Allocator* alloc, int B) {
    long before = alloc->total_elems;
    enc_reg_forward((EncWeights*)weights, (EncActs*)activations, alloc, B, false);
    memlog("encoder rollout activations", B, alloc, before);
}
static void enc_reg_train(void* weights, void* activations, Allocator* acts, Allocator* grads, int B) {
    auto* w = (EncWeights*)weights; auto* a = (EncActs*)activations; int H = w->hidden, D = w->D, I = w->I, FD = w->flat_dim, FI = w->flat_in, JW = w->joined_w;
    long before = acts->total_elems;
    enc_reg_forward(w, a, acts, B, w->full_rows);
    a->grad_fused = {.shape = {B, H}}; a->grad_joined = {.shape = {B, JW}}; a->grad_flat = {.shape = {B, FD}};
    for (auto* t : {&a->grad_fused, &a->grad_joined, &a->grad_flat}) alloc_register(acts, t);
    if (w->ent_attn) {
        int cap2 = a->cap[2];
        a->ent_dkv = {.shape = {cap2, D}};        /* bf16 (cap2, 2*D) */
        a->ent_dh2_attn = {.shape = {cap2, D / 2}}; /* bf16 (cap2, D) */
        a->ent_dq = {.shape = {B, D}};
        a->grad_flat_attn = {.shape = {B, FD}};
        alloc_register(acts, &a->ent_dkv); alloc_register(acts, &a->ent_dh2_attn);
        alloc_register(acts, &a->ent_dq); alloc_register(acts, &a->grad_flat_attn);
    }
    if (w->pre_ffn) {
        a->g_u_ln = {.shape = {B, H}}; a->g_pre_f = {.shape = {B, w->pre_ffn}};
        alloc_register(acts, &a->g_u_ln); alloc_register(acts, &a->g_pre_f);
    }
    long acc = 0;   /* dW1's fp32 (I, kpad) */
    for (int s = 0; s < SETS; s++) {
        a->dh2[s] = {.shape = {a->cap[s], D / 2}}; alloc_register(acts, &a->dh2[s]);
        if (D % 128 == 0 && pool4_ok(D, JW, FD + s * 2 * D)) { a->h2pos[s] = {.shape = {a->cap[s], D / 32}}; alloc_register(acts, &a->h2pos[s]); }
        if (I % 128 == 0 && a->cap[s] >= LT_AUX_MIN_ROWS) {
            a->relu_mask[s] = {.shape = {a->cap[s], I / 32}}; alloc_register(acts, &a->relu_mask[s]);
        }
        acc = std::max(acc, (long)I * SPEC[s].kpad);
    }
    a->acc = {.shape = {acc}}; alloc_register(acts, &a->acc);
    /* gradients in reg_params order */
    for (int s = 0; s < SETS; s++) {
        a->wgrad_w1[s] = {.shape = {I, SPEC[s].features}}; alloc_register(grads, &a->wgrad_w1[s]);
        a->wgrad_w2[s] = {.shape = {D, I}}; alloc_register(grads, &a->wgrad_w2[s]);
    }
    a->wgrad_embedding = {.shape = {IDS, I}}; alloc_register(grads, &a->wgrad_embedding);
    a->wgrad_flat = {.shape = {FD, FI}}; alloc_register(grads, &a->wgrad_flat);
    if (w->ent_attn) {
        a->wgrad_ent_kv = {.shape = {2 * D, D}}; alloc_register(grads, &a->wgrad_ent_kv);
        a->wgrad_ent_q = {.shape = {D, FD}}; alloc_register(grads, &a->wgrad_ent_q);
        a->wgrad_ent_q0 = {.shape = {D}}; alloc_register(grads, &a->wgrad_ent_q0);
    }
    a->wgrad_fusion = {.shape = {H, JW}}; alloc_register(grads, &a->wgrad_fusion);
    if (w->pre_ffn) {
        a->wgrad_pre_ffn_in = {.shape = {w->pre_ffn, H}}; alloc_register(grads, &a->wgrad_pre_ffn_in);
        a->wgrad_pre_ffn_out = {.shape = {H, w->pre_ffn}}; alloc_register(grads, &a->wgrad_pre_ffn_out);
    }
    g_v4_overflow = &a->overflow; g_v4_totals = &a->totals; g_v4_train_rows = B;
    memlog("encoder train activations", B, acts, before);
}
static void* enc_create(void* self) {
    auto* encoder = (Encoder*)self;
    if (encoder->in_dim != STRIDE)
        throw std::runtime_error("Bopl v4 expects " + std::to_string(STRIDE) + " observation floats per row, got " + std::to_string(encoder->in_dim));
    auto* w = (EncWeights*)calloc(1, sizeof(EncWeights));
    w->hidden = encoder->out_dim;
    lt_workspace();
    w->D = env_int("BOPL4_SET_DIM", BOPL4_SET_DIM);
    w->I = env_int("BOPL4_SET_INNER", BOPL4_SET_INNER);
    w->flat_dim = env_int("BOPL4_FLAT_DIM", BOPL4_FLAT_DIM);
    w->mean_pool = env_int("BOPL4_MEAN_POOL", 1);
    w->ent_attn = env_int("BOPL4_ENT_ATTN", 0);
    w->pre_ffn = env_int("BOPL4_PRE_FFN_DIM", 0);
    w->geo_ext = env_int("BOPL4_GEO_EXT_ON", 0);
    if (w->D % 64 || w->I % 64 || w->D > 1024 || w->I > 1024) throw std::runtime_error("Bopl v4: set_dim and set_inner must be multiples of 64");
    if (w->ent_attn < 0 || w->ent_attn > ENT_ATTN_MAX_H || (w->ent_attn > 0 && (w->D % w->ent_attn != 0 || w->D / w->ent_attn > 32)))
        throw std::runtime_error("Bopl v4: ent_attn must be 0 or divide set_dim with head_dim <= 32");
    if (w->pre_ffn < 0 || w->pre_ffn % 8 || w->pre_ffn > 1024) throw std::runtime_error("Bopl v4: pre_ffn_dim must be a multiple of 8 <= 1024");
    if (w->geo_ext != 0 && w->geo_ext != 1) throw std::runtime_error("Bopl v4: geo_ext must be 0 or 1");
    w->flat_in = FLAT + (w->geo_ext ? GEO_EXT : 0);
    w->joined_w = w->flat_dim + SETS * 2 * w->D + (w->ent_attn ? w->D : 0);
    for (int s = 0; s < SETS; s++) w->budget[s] = DEFAULT_BUDGET[s];
    if (const char* b = std::getenv("BOPL4_ROW_BUDGET")) {
        int p, sl, e, l;
        if (sscanf(b, "%d,%d,%d,%d", &p, &sl, &e, &l) == 4) { w->budget[0] = p; w->budget[1] = sl; w->budget[2] = e; w->budget[3] = l; }
    }
    /* BOPL4_FULL_ROWS=1: every row; "p,s,e,l": each sample's first rows of each set
     * (a set's rows past its cap in one sample are dropped from that sample only;
     * caps at least the game's most rows per sample keep it exact with less memory). */
    for (int s = 0; s < SETS; s++) w->full_keep[s] = SPEC[s].rows;
    if (const char* f = std::getenv("BOPL4_FULL_ROWS")) {
        int k[SETS];
        if (sscanf(f, "%d,%d,%d,%d", &k[0], &k[1], &k[2], &k[3]) == 4) {
            w->full_rows = 1;
            for (int s = 0; s < SETS; s++) {
                if (k[s] < 1) throw std::runtime_error("Bopl v4: BOPL4_FULL_ROWS caps must be positive");
                w->full_keep[s] = k[s] < SPEC[s].rows ? k[s] : SPEC[s].rows;
            }
        } else w->full_rows = std::atoi(f) != 0;
    }
    return w;
}
static void enc_free(void* v) { free(v); }

static void enc_bind_gather(void* activations, const precision_t* rollout_obs, const int* idx, int T, int B_total) {
    auto* a = (EncActs*)activations;
    a->gather = Gather{rollout_obs, idx, T, B_total};
    a->cache.valid = 0;   /* filled for this binding by the next enc_precompute */
}

/* ---- decoder module ------------------------------------------------------ */
struct DecWeights {
    DecoderWeights base;       /* the trainer casts decoder weights to DecoderWeights to read .continuous */
    PrecisionTensor ffn_in, ffn_out, actor, critic_in, critic_b1, critic_b2, critic_out;
    PrecisionTensor belief_b1, belief_b2;  /* belief_aux > 0: (BELIEF_DIM, H), (PRIV, BELIEF_DIM) */
    int hidden, od, ffn, cdim, privileged, detach;
    int critic_bins, belief_aux;
    int arows;                 /* actor rows: od, or od + 1 when cdim == 0 (v3-style shared linear value, the v4-critic-shared ablation) */
};
struct DecActs {
    DecoderActivations base;   /* out, grad_out, saved_input, grad_input, ..., od1_pad: read by the trainer */
    int B, od1;
    const float* saved_priv;
    PrecisionTensor actor_pad, wgrad_actor_pad;
    PrecisionTensor ln1, f, y, zin, z, z2, ln3, value, critic_logits;   /* lnin, ln2 and bblk exist only as the bf16 GEMM operands below */
    FloatTensor m1, r1, min_, rin, m2, r2, m3, r3;
    /* bf16 operands of the critic GEMMs (cublasLt, fp32 accumulation): the
     * weights, the forward inputs (reused by the weight gradients) and the
     * output gradients; 2 per int */
    IntTensor cin_b, b1_b, b2_b, lnin_b, ln2_b, bblk_b, g_z_b, g_b_b, g_z2_b;
    /* The critic block's ReLU bitmask (B, C / 32), written by the forward
     * GEMM's RELU_AUX epilogue and applied by the backward's DRELU epilogue
     * (training, B >= LT_AUX_MIN_ROWS); without it the ReLU backward is a
     * kernel. Only the bf16 GEMMs: for fp32 operands cublasLt runs RELU_AUX
     * and DRELU as a separate epilogue kernel (measured: 0.38 / 0.45 ms per
     * call on the FFN, slower than the elementwise kernels they replace), so
     * the FFN keeps the plain fused RELU forward and a kernel backward. */
    IntTensor b1_mask;
    /* training */
    PrecisionTensor g_y, g_f, g_ln1, gv, g_critic_logits, g_ln3, g_b, g_ln2, g_z, g_lnin;
    PrecisionTensor belief_h, belief_pred, g_belief_h, g_belief_pred, g_belief_y;
    PrecisionTensor wgrad_ffn_in, wgrad_ffn_out, wgrad_actor, wgrad_critic_in, wgrad_b1, wgrad_b2, wgrad_critic_out;
    PrecisionTensor wgrad_belief_b1, wgrad_belief_b2;
};
__global__ void pad_rows(float* dst, const float* src, int rows, int rows_pad, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows_pad * cols) return;
    dst[i] = i < rows * cols ? src[i] : 0.0f;
}
__global__ void write_column(float* out, int ld, int col, const float* v, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) out[(long)i * ld + col] = v[i];
}
__global__ void read_column(const float* out, int ld, int col, float* v, int rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) v[i] = out[(long)i * ld + col];
}
static PrecisionTensor dec_forward(void* weights, void* activations, PrecisionTensor input, cudaStream_t stream) {
    auto* w = (DecWeights*)weights; auto* a = (DecActs*)activations;
    int B = a->B, H = w->hidden, od1 = a->od1, pad = a->base.od1_pad > 0 ? a->base.od1_pad : od1;
    if (a->base.saved_input.data) puf_copy(&a->base.saved_input, &input, stream);
    prof_mark("dec.start", stream);
    PrecisionTensor h = input;
    PrecisionTensor vout = {.data = w->critic_out.data, .shape = {1, w->cdim}};
    /* y = h + FFN(LN(h)) */
    PrecisionTensor* y = &a->y;
    if (w->ffn) {
        ln_fwd(h.data, H, nullptr, 0, B, nullptr, a->ln1.data, nullptr, a->m1.data, a->r1.data, stream);
        int F = w->ffn;
        /* f = ReLU(ln1 W_in^T) with the ReLU in the epilogue; y = h + f W_out^T with h as the addend */
        lt_gemm32(false, true, B, F, H, a->ln1.data, H, w->ffn_in.data, H, nullptr, a->f.data, F, CUBLASLT_EPILOGUE_RELU, stream);
        lt_gemm32(false, true, B, H, F, a->f.data, F, w->ffn_out.data, F, h.data, a->y.data, H, CUBLASLT_EPILOGUE_DEFAULT, stream);
    } else {
        a->y.data = h.data;   /* y = h: the network's output, intact through the backward */
    }
    prof_mark("dec.ffn", stream);
    /* logits: actor rows then zero rows to the padded width */
    pad_rows<<<grid_size(pad * H), BLOCK_SIZE, 0, stream>>>(a->actor_pad.data, w->actor.data, w->arows, pad, H);
    puf_mm(y, &a->actor_pad, &a->base.out, stream);
    prof_mark("dec.actor", stream);
    /* value */
    if (w->cdim) {
        const float* priv = w->privileged ? g_v4_privileged : nullptr;
        if (w->privileged && g_v4_privileged_rows != B) throw std::runtime_error("Bopl v4 decoder: privileged rows do not match the batch");
        int P = w->privileged ? PRIV : 0, W = H + P;
        int C = w->cdim;
        /* zin = [y | priv], saved for the backward; LN(zin) straight to its bf16 GEMM operand.
         * The critic GEMMs run bf16 on tensor cores (fp32 accumulation, fp32 outputs). */
        ln_fwd(y->data, H, priv, P, B, a->zin.data, nullptr, bfp(a->lnin_b), a->min_.data, a->rin.data, stream);
        to_bf16<<<grid_size(C * W), BLOCK_SIZE, 0, stream>>>(w->critic_in.data, bfp(a->cin_b), C * W);
        to_bf16<<<grid_size(C * C), BLOCK_SIZE, 0, stream>>>(w->critic_b1.data, bfp(a->b1_b), C * C);
        to_bf16<<<grid_size(C * C), BLOCK_SIZE, 0, stream>>>(w->critic_b2.data, bfp(a->b2_b), C * C);
        lt_gemm(false, true, B, C, W, bfp(a->lnin_b), W, bfp(a->cin_b), W, nullptr, a->z.data, C, false, CUBLASLT_EPILOGUE_DEFAULT, stream);
        prof_mark("dec.critic_in", stream);
        ln_fwd(a->z.data, C, nullptr, 0, B, nullptr, nullptr, bfp(a->ln2_b), a->m2.data, a->r2.data, stream);
        /* bblk = ReLU(ln2 B1^T) written bf16 by the epilogue (the next GEMM's operand), its bitmask for the
         * backward's DRELU when registered; z2 = z + bblk B2^T with z as the addend */
        void* b1mask = a->b1_mask.data;
        lt_gemm(false, true, B, C, C, bfp(a->ln2_b), C, bfp(a->b1_b), C, nullptr, bfp(a->bblk_b), C, true,
                b1mask ? CUBLASLT_EPILOGUE_RELU_AUX : CUBLASLT_EPILOGUE_RELU, stream, b1mask);
        lt_gemm(false, true, B, C, C, bfp(a->bblk_b), C, bfp(a->b2_b), C, a->z.data, a->z2.data, C, false, CUBLASLT_EPILOGUE_DEFAULT, stream);
        prof_mark("dec.critic_block", stream);
        ln_fwd(a->z2.data, C, nullptr, 0, B, nullptr, a->ln3.data, nullptr, a->m3.data, a->r3.data, stream);
        if (w->critic_bins) {
            puf_mm(&a->ln3, &w->critic_out, &a->critic_logits, stream);
            hl_gauss_expected<<<(B + 7) / 8, 256, 0, stream>>>(a->critic_logits.data, a->value.data, a->base.out.data, pad, w->od, B, w->critic_bins, BOPL4_CRITIC_VMIN, BOPL4_CRITIC_VMAX);
        } else {
            puf_mm(&a->ln3, &vout, &a->value, stream);
            write_column<<<grid_size(B), BLOCK_SIZE, 0, stream>>>(a->base.out.data, pad, w->od, a->value.data, B);
        }
    }
    a->saved_priv = g_v4_privileged;
    if (w->belief_aux && a->belief_h.data) {
        lt_gemm32(false, true, B, BELIEF_DIM, H, y->data, H, w->belief_b1.data, H, nullptr, a->belief_h.data, BELIEF_DIM, CUBLASLT_EPILOGUE_RELU, stream);
        lt_gemm32(false, true, B, PRIV, BELIEF_DIM, a->belief_h.data, BELIEF_DIM, w->belief_b2.data, BELIEF_DIM, nullptr, a->belief_pred.data, PRIV, CUBLASLT_EPILOGUE_DEFAULT, stream);
    }
    prof_mark("dec.value", stream);
    return a->base.out;
}
static PrecisionTensor dec_backward(void* weights, void* activations, FloatTensor grad_logits, FloatTensor grad_logstd,
                                    FloatTensor grad_value, cudaStream_t stream) {
    auto* w = (DecWeights*)weights; auto* a = (DecActs*)activations;
    int B = a->B, H = w->hidden, od = w->od, pad = a->base.od1_pad;
    if (!g_bopl_decoder_grad_fused)
        assemble_decoder_grad<<<grid_size(B * pad), BLOCK_SIZE, 0, stream>>>(a->base.grad_out.data, grad_logits.data, grad_value.data, B, od, pad);
    prof_mark("bwd.dec.start", stream);
    /* actor */
    puf_mm_tn(&a->base.grad_out, &a->y, &a->wgrad_actor_pad, stream);
    cudaMemcpyAsync(a->wgrad_actor.data, a->wgrad_actor_pad.data, (size_t)w->arows * H * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    puf_mm_nn(&a->base.grad_out, &a->actor_pad, &a->g_y, stream);   /* rows >= arows of actor_pad are zero */
    prof_mark("bwd.dec.actor", stream);
    /* DFBT direct present-state belief aux (training only): dense per-frame gradient into y & MinGRU */
    if (w->belief_aux && a->belief_h.data) {
        if (g_v4_belief_scale > 0.0f && a->saved_priv) {
            belief_mse_grad<<<grid_size(B * PRIV), BLOCK_SIZE, 0, stream>>>(a->belief_pred.data, a->saved_priv, a->g_belief_pred.data, B * PRIV, g_v4_belief_scale);
            puf_mm_tn(&a->g_belief_pred, &a->belief_h, &a->wgrad_belief_b2, stream);
            puf_mm_nn(&a->g_belief_pred, &w->belief_b2, &a->g_belief_h, stream);
            relu_grad_from4<<<grid_size(B * BELIEF_DIM / 4), BLOCK_SIZE, 0, stream>>>(a->g_belief_h.data, BELIEF_DIM, a->belief_h.data, BELIEF_DIM, a->g_belief_h.data, B, BELIEF_DIM);
            puf_mm_tn(&a->g_belief_h, &a->y, &a->wgrad_belief_b1, stream);
            puf_mm_nn(&a->g_belief_h, &w->belief_b1, &a->g_belief_y, stream);
            add_into<<<grid_size(B * H), BLOCK_SIZE, 0, stream>>>(a->g_y.data, a->g_belief_y.data, B * H);
        } else {
            cudaMemsetAsync(a->wgrad_belief_b1.data, 0, (size_t)BELIEF_DIM * H * sizeof(float), stream);
            cudaMemsetAsync(a->wgrad_belief_b2.data, 0, (size_t)PRIV * BELIEF_DIM * sizeof(float), stream);
        }
    }
    /* critic */
    if (w->cdim) {
        int C = w->cdim, P = w->privileged ? PRIV : 0, W = H + P;
        if (w->critic_bins) {
            if (g_v4_hl_returns) {
                hl_gauss_ce_grad<<<(B + 7) / 8, 256, 0, stream>>>(a->critic_logits.data, g_v4_hl_returns, a->g_critic_logits.data, B, w->critic_bins, BOPL4_CRITIC_VMIN, BOPL4_CRITIC_VMAX, g_v4_hl_vf_scale);
            } else {
                read_column<<<grid_size(B), BLOCK_SIZE, 0, stream>>>(a->base.grad_out.data, pad, od, a->gv.data, B);
                hl_gauss_val_grad<<<(B + 7) / 8, 256, 0, stream>>>(a->critic_logits.data, a->gv.data, a->g_critic_logits.data, B, w->critic_bins, BOPL4_CRITIC_VMIN, BOPL4_CRITIC_VMAX);
            }
            puf_mm_tn(&a->g_critic_logits, &a->ln3, &a->wgrad_critic_out, stream);
            puf_mm_nn(&a->g_critic_logits, &w->critic_out, &a->g_ln3, stream);
        } else {
            read_column<<<grid_size(B), BLOCK_SIZE, 0, stream>>>(a->base.grad_out.data, pad, od, a->gv.data, B);
            puf_mm_tn(&a->gv, &a->ln3, &a->wgrad_critic_out, stream);
            PrecisionTensor vout = {.data = w->critic_out.data, .shape = {1, C}};
            puf_mm_nn(&a->gv, &vout, &a->g_ln3, stream);
        }
        prof_mark("bwd.dec.value_gemms", stream);
        /* g_z2 = LN3 backward, into g_z (the residual: g_z = g_z2 + LN2 backward below) and its bf16 copy for the GEMMs */
        ln_bwd(a->g_ln3.data, a->z2.data, a->m3.data, a->r3.data, C, B, a->g_z.data, C, C, 0, bfp(a->g_z2_b), stream);
        prof_mark("bwd.dec.ln3_bwd", stream);
        /* bf16 operands as in the forward: dW = dY^T X, dX = dY W */
        lt_gemm(true, false, C, C, B, bfp(a->g_z2_b), C, bfp(a->bblk_b), C, nullptr, a->wgrad_b2.data, C, false, CUBLASLT_EPILOGUE_DEFAULT, stream);
        if (a->b1_mask.data)   /* g_b_b = (g_z2 B2) * ReLU'(bblk) by the DRELU epilogue, bf16 */
            lt_gemm(false, false, B, C, C, bfp(a->g_z2_b), C, bfp(a->b2_b), C, nullptr, bfp(a->g_b_b), C, true, CUBLASLT_EPILOGUE_DRELU, stream, a->b1_mask.data);
        else {
            lt_gemm(false, false, B, C, C, bfp(a->g_z2_b), C, bfp(a->b2_b), C, nullptr, a->g_b.data, C, false, CUBLASLT_EPILOGUE_DEFAULT, stream);
            if (ew4_ok(C, C, C, a->g_b.data, bfp(a->bblk_b), bfp(a->g_b_b)))
                relu_grad_bf16x4<<<grid_long((long)B * C / 4), BLOCK_SIZE, 0, stream>>>(a->g_b.data, bfp(a->bblk_b), bfp(a->g_b_b), (long)B * C / 4);
            else relu_grad_bf16<<<grid_long((long)B * C), BLOCK_SIZE, 0, stream>>>(a->g_b.data, bfp(a->bblk_b), bfp(a->g_b_b), (long)B * C);
        }
        lt_gemm(true, false, C, C, B, bfp(a->g_b_b), C, bfp(a->ln2_b), C, nullptr, a->wgrad_b1.data, C, false, CUBLASLT_EPILOGUE_DEFAULT, stream);
        lt_gemm(false, false, B, C, C, bfp(a->g_b_b), C, bfp(a->b1_b), C, nullptr, a->g_ln2.data, C, false, CUBLASLT_EPILOGUE_DEFAULT, stream);
        prof_mark("bwd.dec.critic_block_gemms", stream);
        ln_bwd(a->g_ln2.data, a->z.data, a->m2.data, a->r2.data, C, B, a->g_z.data, C, C, 1, bfp(a->g_z_b), stream);
        prof_mark("bwd.dec.ln2_bwd", stream);
        lt_gemm(true, false, C, W, B, bfp(a->g_z_b), C, bfp(a->lnin_b), W, nullptr, a->wgrad_critic_in.data, W, false, CUBLASLT_EPILOGUE_DEFAULT, stream);
        lt_gemm(false, false, B, W, C, bfp(a->g_z_b), C, bfp(a->cin_b), W, nullptr, a->g_lnin.data, W, false, CUBLASLT_EPILOGUE_DEFAULT, stream);
        /* g_y += LN_in backward [:, :H] (the privileged columns' gradient goes nowhere; detached: nothing flows to y) */
        if (!w->detach)
            ln_bwd(a->g_lnin.data, a->zin.data, a->min_.data, a->rin.data, W, B, a->g_y.data, H, H, 1, nullptr, stream);
        prof_mark("bwd.dec.critic_in", stream);
    }
    /* FFN: grad_h = g_y + LN_bwd(W_i^T (ReLU' * W_o^T g_y)) */
    if (w->ffn) {
        puf_copy(&a->base.grad_input, &a->g_y, stream);
        int F = w->ffn;
        puf_mm_tn(&a->g_y, &a->f, &a->wgrad_ffn_out, stream);
        puf_mm_nn(&a->g_y, &w->ffn_out, &a->g_f, stream);
        if (ew4_ok(F, F, F, a->g_f.data, a->f.data, a->g_f.data))
            relu_grad_from4<<<grid_size(B * F / 4), BLOCK_SIZE, 0, stream>>>(a->g_f.data, F, a->f.data, F, a->g_f.data, B, F);
        else relu_grad_from<<<grid_size(B * F), BLOCK_SIZE, 0, stream>>>(a->g_f.data, F, a->f.data, F, a->g_f.data, B, F);
        puf_mm_tn(&a->g_f, &a->ln1, &a->wgrad_ffn_in, stream);
        puf_mm_nn(&a->g_f, &w->ffn_in, &a->g_ln1, stream);
        ln_bwd(a->g_ln1.data, a->base.saved_input.data, a->m1.data, a->r1.data, H, B, a->base.grad_input.data, H, H, 1, nullptr, stream);
    }
    (void)grad_logstd;
    prof_mark("bwd.dec.ffn", stream);
    return w->ffn ? a->base.grad_input : a->g_y;
}
static void dec_init(void* weights, ulong* seed, cudaStream_t stream) {
    auto* w = (DecWeights*)weights;
    if (w->ffn) { puf_kaiming_init(&w->ffn_in, std::sqrt(2.0f), (*seed)++, stream); puf_kaiming_init(&w->ffn_out, 0.1f, (*seed)++, stream); }
    puf_kaiming_init(&w->actor, 1.0f, (*seed)++, stream);
    if (w->cdim) {
        puf_kaiming_init(&w->critic_in, std::sqrt(2.0f), (*seed)++, stream);
        puf_kaiming_init(&w->critic_b1, std::sqrt(2.0f), (*seed)++, stream);
        puf_kaiming_init(&w->critic_b2, 0.1f, (*seed)++, stream);
        if (w->critic_bins) {
            cudaMemsetAsync(w->critic_out.data, 0, (size_t)w->critic_bins * w->cdim * sizeof(float), stream);
        } else {
            PrecisionTensor v = {.data = w->critic_out.data, .shape = {1, w->cdim}};
            puf_kaiming_init(&v, 1.0f, (*seed)++, stream);
        }
    }
    if (w->belief_aux) {
        puf_kaiming_init(&w->belief_b1, std::sqrt(2.0f), (*seed)++, stream);
        puf_kaiming_init(&w->belief_b2, 0.1f, (*seed)++, stream);
    }
}
static void dec_reg_params(void* weights, Allocator* alloc) {
    auto* w = (DecWeights*)weights; int H = w->hidden;
    if (w->ffn) {
        w->ffn_in = {.shape = {w->ffn, H}}; reg_aligned(alloc, &w->ffn_in);
        w->ffn_out = {.shape = {H, w->ffn}}; reg_aligned(alloc, &w->ffn_out);
    }
    w->arows = w->od + (w->cdim ? 0 : 1);
    w->actor = {.shape = {w->arows, H}}; reg_aligned(alloc, &w->actor);
    if (w->cdim) {
        w->critic_in = {.shape = {w->cdim, H + (w->privileged ? PRIV : 0)}}; reg_aligned(alloc, &w->critic_in);
        w->critic_b1 = {.shape = {w->cdim, w->cdim}}; reg_aligned(alloc, &w->critic_b1);
        w->critic_b2 = {.shape = {w->cdim, w->cdim}}; reg_aligned(alloc, &w->critic_b2);
        if (w->critic_bins) {
            w->critic_out = {.shape = {w->critic_bins, w->cdim}}; reg_aligned(alloc, &w->critic_out);
        } else {
            /* 1-D: Muon leaves vectors to momentum SGD; the CPU loader reads it as (1, cdim). */
            w->critic_out = {.shape = {w->cdim}}; reg_aligned(alloc, &w->critic_out);
        }
    }
    if (w->belief_aux) {
        w->belief_b1 = {.shape = {BELIEF_DIM, H}}; reg_aligned(alloc, &w->belief_b1);
        w->belief_b2 = {.shape = {PRIV, BELIEF_DIM}}; reg_aligned(alloc, &w->belief_b2);
    }
}
static void dec_reg_forward(DecWeights* w, DecActs* a, Allocator* alloc, int B, int pad) {
    int H = w->hidden, C = w->cdim, W = H + (w->privileged ? PRIV : 0);
    a->B = B; a->od1 = w->od + 1;
    a->base.out = {.shape = {B, pad}}; alloc_register(alloc, &a->base.out);
    a->actor_pad = {.shape = {pad, H}}; alloc_register(alloc, &a->actor_pad);
    a->y = {.shape = {B, H}};
    if (w->ffn) {
        alloc_register(alloc, &a->y);
        a->ln1 = {.shape = {B, H}}; a->f = {.shape = {B, w->ffn}};
        alloc_register(alloc, &a->ln1); alloc_register(alloc, &a->f);
        a->m1 = {.shape = {B}}; a->r1 = {.shape = {B}}; alloc_register(alloc, &a->m1); alloc_register(alloc, &a->r1);
    }
    if (C) {
        a->zin = {.shape = {B, W}}; a->z = {.shape = {B, C}}; a->z2 = {.shape = {B, C}}; a->ln3 = {.shape = {B, C}}; a->value = {.shape = {B, 1}};
        for (auto* t : {&a->zin, &a->z, &a->z2, &a->ln3, &a->value}) alloc_register(alloc, t);
        if (w->critic_bins) { a->critic_logits = {.shape = {B, w->critic_bins}}; alloc_register(alloc, &a->critic_logits); }
        for (auto* t : {&a->min_, &a->rin, &a->m2, &a->r2, &a->m3, &a->r3}) { *t = {.shape = {B}}; alloc_register(alloc, t); }
        if (W % 8 || C % 8) throw std::runtime_error("Bopl v4: the critic widths must be multiples of 8 (bf16 GEMM operands)");
        a->cin_b = {.shape = {C, W / 2}}; a->b1_b = {.shape = {C, C / 2}}; a->b2_b = {.shape = {C, C / 2}};
        a->lnin_b = {.shape = {B, W / 2}}; a->ln2_b = {.shape = {B, C / 2}}; a->bblk_b = {.shape = {B, C / 2}};
        for (auto* t : {&a->cin_b, &a->b1_b, &a->b2_b, &a->lnin_b, &a->ln2_b, &a->bblk_b}) alloc_register(alloc, t);
    }
}
static void dec_reg_rollout(void* weights, void* activations, Allocator* alloc, int B) {
    auto* w = (DecWeights*)weights; auto* a = (DecActs*)activations;
    a->base.od1_pad = 0;
    dec_reg_forward(w, a, alloc, B, w->od + 1);
}
static void dec_reg_train(void* weights, void* activations, Allocator* acts, Allocator* grads, int B) {
    auto* w = (DecWeights*)weights; auto* a = (DecActs*)activations; int H = w->hidden, C = w->cdim, W = H + (w->privileged ? PRIV : 0);
    int pad = decoder_padded_width(w->od + 1);
    a->base.od1_pad = pad;
    long before = acts->total_elems;
    dec_reg_forward(w, a, acts, B, pad);
    a->base.grad_out = {.shape = {B, pad}}; a->base.saved_input = {.shape = {B, H}}; a->base.grad_input = {.shape = {B, H}};
    a->wgrad_actor_pad = {.shape = {pad, H}}; a->g_y = {.shape = {B, H}}; a->g_ln1 = {.shape = {B, H}};
    for (auto* t : {&a->base.grad_out, &a->wgrad_actor_pad, &a->g_y}) alloc_register(acts, t);
    /* without the FFN, y is the input and the input gradient is g_y: no saved input, no copies */
    if (w->ffn) {
        a->g_f = {.shape = {B, w->ffn}};
        for (auto* t : {&a->base.saved_input, &a->base.grad_input, &a->g_ln1, &a->g_f}) alloc_register(acts, t);
    }
    /* the critic block's ReLU bitmask (RELU_AUX rounds like RELU from LT_AUX_MIN_ROWS up; the width must be a multiple of 128 bits) */
    if (C && B >= LT_AUX_MIN_ROWS && C % 128 == 0) { a->b1_mask = {.shape = {B, C / 32}}; alloc_register(acts, &a->b1_mask); }
    if (C) {
        a->gv = {.shape = {B, 1}}; a->g_ln3 = {.shape = {B, C}};
        a->g_ln2 = {.shape = {B, C}}; a->g_z = {.shape = {B, C}}; a->g_lnin = {.shape = {B, W}};
        for (auto* t : {&a->gv, &a->g_ln3, &a->g_ln2, &a->g_z, &a->g_lnin}) alloc_register(acts, t);
        if (w->critic_bins) { a->g_critic_logits = {.shape = {B, w->critic_bins}}; alloc_register(acts, &a->g_critic_logits); }
        if (!a->b1_mask.data) { a->g_b = {.shape = {B, C}}; alloc_register(acts, &a->g_b); }   /* the fp32 ReLU-backward input when no DRELU */
        a->g_z_b = {.shape = {B, C / 2}}; a->g_b_b = {.shape = {B, C / 2}}; a->g_z2_b = {.shape = {B, C / 2}};
        for (auto* t : {&a->g_z_b, &a->g_b_b, &a->g_z2_b}) alloc_register(acts, t);
    }
    if (w->belief_aux) {
        a->belief_h = {.shape = {B, BELIEF_DIM}}; a->belief_pred = {.shape = {B, PRIV}};
        a->g_belief_h = {.shape = {B, BELIEF_DIM}}; a->g_belief_pred = {.shape = {B, PRIV}};
        a->g_belief_y = {.shape = {B, H}};
        for (auto* t : {&a->belief_h, &a->belief_pred, &a->g_belief_h, &a->g_belief_pred, &a->g_belief_y}) alloc_register(acts, t);
    }
    /* gradients in reg_params order */
    if (w->ffn) {
        a->wgrad_ffn_in = {.shape = {w->ffn, H}}; alloc_register(grads, &a->wgrad_ffn_in);
        a->wgrad_ffn_out = {.shape = {H, w->ffn}}; alloc_register(grads, &a->wgrad_ffn_out);
    }
    a->wgrad_actor = {.shape = {w->arows, H}}; alloc_register(grads, &a->wgrad_actor);
    if (C) {
        a->wgrad_critic_in = {.shape = {C, W}}; alloc_register(grads, &a->wgrad_critic_in);
        a->wgrad_b1 = {.shape = {C, C}}; alloc_register(grads, &a->wgrad_b1);
        a->wgrad_b2 = {.shape = {C, C}}; alloc_register(grads, &a->wgrad_b2);
        a->wgrad_critic_out = {.shape = {w->critic_bins ? w->critic_bins : 1, C}}; alloc_register(grads, &a->wgrad_critic_out);
    }
    if (w->belief_aux) {
        a->wgrad_belief_b1 = {.shape = {BELIEF_DIM, H}}; alloc_register(grads, &a->wgrad_belief_b1);
        a->wgrad_belief_b2 = {.shape = {PRIV, BELIEF_DIM}}; alloc_register(grads, &a->wgrad_belief_b2);
    }
    memlog("decoder train activations", B, acts, before);
}
static void* dec_create(void* self) {
    auto* d = (Decoder*)self;
    auto* w = (DecWeights*)calloc(1, sizeof(DecWeights));
    w->base.hidden_dim = d->hidden_dim; w->base.output_dim = d->output_dim; w->base.continuous = false;
    w->hidden = d->hidden_dim; w->od = d->output_dim;
    lt_workspace();
    w->ffn = env_int("BOPL4_FFN_DIM", BOPL4_FFN_DIM);
    w->cdim = env_int("BOPL4_CRITIC_DIM", BOPL4_CRITIC_DIM);
    w->privileged = env_int("BOPL4_CRITIC_PRIVILEGED", 1);
    w->detach = env_int("BOPL4_CRITIC_DETACH", 0);
    w->critic_bins = env_int("BOPL4_CRITIC_BINS", 0);
    w->belief_aux = env_int("BOPL4_BELIEF_AUX", 0);
    if (w->critic_bins < 0 || w->critic_bins > 32) throw std::runtime_error("Bopl v4: critic_bins must be in 0..32");
    if (w->critic_bins > 0 && w->cdim == 0) throw std::runtime_error("Bopl v4: critic_bins requires critic_dim > 0");
    if (w->belief_aux != 0 && w->belief_aux != 1) throw std::runtime_error("Bopl v4: belief_aux must be 0 or 1");
    if (d->continuous) throw std::runtime_error("Bopl v4 decoder is discrete");
    return w;
}
static void dec_free(void* v) { free(v); }

} // namespace v4

static void bopl_v4_set_train_targets(const float* returns, float hl_vf_scale, float belief_scale) {
    v4::g_v4_hl_returns = returns;
    v4::g_v4_hl_vf_scale = hl_vf_scale;
    v4::g_v4_belief_scale = belief_scale;
}
static float bopl_v4_belief_coef_val() { return v4::bopl_v4_belief_coef(); }

static void bopl_create_v4_encoder(Encoder* encoder) {
    *encoder = Encoder{
        .forward = v4::enc_forward, .backward = v4::enc_backward, .init_weights = v4::enc_init, .reg_params = v4::enc_reg_params,
        .reg_train = v4::enc_reg_train, .reg_rollout = v4::enc_reg_rollout, .create_weights = v4::enc_create,
        .free_weights = v4::enc_free, .free_activations = v4::enc_free, .in_dim = encoder->in_dim, .out_dim = encoder->out_dim,
        .activation_size = sizeof(v4::EncActs),
    };
}
static void bopl_create_v4_decoder(Decoder* decoder) {
    *decoder = Decoder{
        .forward = v4::dec_forward, .backward = v4::dec_backward, .init_weights = v4::dec_init, .reg_params = v4::dec_reg_params,
        .reg_train = v4::dec_reg_train, .reg_rollout = v4::dec_reg_rollout, .create_weights = v4::dec_create,
        .free_weights = v4::dec_free, .free_activations = v4::dec_free,
        .hidden_dim = decoder->hidden_dim, .output_dim = decoder->output_dim, .continuous = decoder->continuous,
        .activation_size = (int)sizeof(v4::DecActs),
    };
}
static bool bopl_is_v4_encoder(const Encoder& e) { return e.forward == v4::enc_forward; }
static void bopl_v4_bind_gather(void* activations, const precision_t* rollout_obs, const int* idx, int T, int B_total) {
    v4::enc_bind_gather(activations, rollout_obs, idx, T, B_total);
}
/* Before a training pass (never under capture): pack-count the minibatch and
 * return the pass's graph key (>= 1; 0 = fixed capacity, see enc_prepass).
 * The trainer keeps one captured train graph per key. */
static int bopl_v4_train_prepass(void* activations, PrecisionTensor obs, cudaStream_t stream) {
    return v4::enc_prepass(activations, obs, stream);
}
/* Once per update, before its passes (never under capture): pack the slot's
 * learner rows (agent % apb < primary) into the row cache the passes gather
 * from (v4::enc_precompute). Needs the gather bound to the slot. */
static void bopl_v4_train_precompute(void* activations, int apb, int primary, cudaStream_t stream) {
    v4::enc_precompute(activations, apb, primary, stream);
}
/* The last training forward's packing, for the trainer's log: out[0..3] the
 * rows past the budget per set (dropped, or kept under BOPL4_FULL_ROWS),
 * out[4..7] the rows packed per set (clamped to the capacity: with no drops,
 * the batch's actual rows, so packed / batch rows is the row budget the batch
 * needed), out[8] the batch rows, out[9..12] the rows BOPL4_FULL_ROWS caps cut
 * from single samples. */
int bopl_v4_overflow(int* out) {
    if (!v4::g_v4_overflow || !v4::g_v4_overflow->data) return -1;
    int ovf[2 * v4::SETS];
    cudaMemcpy(ovf, v4::g_v4_overflow->data, sizeof(ovf), cudaMemcpyDeviceToHost);
    memcpy(out, ovf, v4::SETS * sizeof(int));
    cudaMemcpy(out + v4::SETS, v4::g_v4_totals->data, v4::SETS * sizeof(int), cudaMemcpyDeviceToHost);
    out[2 * v4::SETS] = v4::g_v4_train_rows;
    memcpy(out + 2 * v4::SETS + 1, ovf + v4::SETS, v4::SETS * sizeof(int));
    return 3 * v4::SETS + 1;
}
#endif
