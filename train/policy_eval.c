/* Evaluation only: expose upstream PufferNet's CPU forward pass with explicit
 * recurrent state. Training and optimization remain in PufferLib's CUDA backend.
 * Compile with the pinned PufferLib src directory on the include path.
 *
 * The decoder row is [aim block(s)] [buttons] [hold] [value] (bopl_aim.h): a
 * plain 277 + 1 row unless the checkpoint trained with a Fourier aim block
 * and/or one aim block per button combo. bopl_policy_eval_step_raw returns
 * the row; bopl_policy_eval_game_logits turns it into the BOPL_LOGITS game
 * logits (plus the value) for a button combo, the one materialisation the
 * CPU evaluator (eval/native_policy.py) and the in-game agent
 * (bopl_agent.c) share, so their logits are bit-identical. */
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#include "puffernet.h"
#include "bopl_set_encoder.h"
#include "bopl_v4_eval.h"
#include "bopl_aim.h"

void bopl_policy_eval_close(void *handle);
typedef struct {
    Weights *weights;
    PufferNet *net;
    BoplSetEncoder *set_encoder;
    BoplV4Eval *v4;                  /* policy v4: encoder + decoder (bopl_v4_eval.h); net holds only the MinGRU */
    size_t state_size;
    int aim_fourier, aim_ar, width;  /* width: decoder logit columns; the row is width + 1 */
    float **mingru_t;                /* bopl_policy_eval_fast: per layer, the projection transposed (hidden, 3 hidden) */
} BoplPolicyEval;

void *bopl_policy_eval_create_aim(const float *data, size_t count, int batch, int observations,
                                  int hidden, int layers, int use_set, int aim_fourier, int aim_ar) {
    /* Multiples of eight have identical flat layouts under upstream's fp32
     * and bf16 allocators, and its CPU reader. Reject ambiguous layouts. */
    if (!data || batch < 1 || observations < 1 || hidden < 8 || hidden % 8 || layers < 1)
        return NULL;
    if (aim_fourier < 0 || aim_fourier > BOPL_AIM_MAX_HARMONICS || aim_ar < 0 || aim_ar > 1) return NULL;
    if (use_set && observations != BOPL_SET_OBS) return NULL;
    int width = bopl_decoder_logits(aim_fourier, aim_ar);
    size_t encoder_count = use_set ? bopl_set_weight_count(hidden) : (size_t)hidden * observations;
    size_t expected = encoder_count + (size_t)hidden * (width + 1)
                    + (size_t)layers * 3 * hidden * hidden;
    size_t states = (size_t)layers * batch * hidden;
    if (count != expected || count > INT_MAX - 7 || states > INT_MAX / 3
        || (size_t)batch * observations > INT_MAX || (size_t)batch * (width + 1) > INT_MAX)
        return NULL;
    for (size_t i = 0; i < count; i++) if (!isfinite(data[i])) return NULL;
    BoplPolicyEval *eval = calloc(1, sizeof(*eval));
    if (!eval) return NULL;
    eval->weights = calloc(1, sizeof(Weights) + (count + 7) * sizeof(float));
    if (!eval->weights) { free(eval); return NULL; }
    eval->weights->data = (float *)(eval->weights + 1);
    eval->weights->size = (int)count + 7;
    memcpy(eval->weights->data, data, count * sizeof(float));
    eval->aim_fourier = aim_fourier; eval->aim_ar = aim_ar; eval->width = width;
    /* Built by hand (not make_puffernet): the decoder is width + 1 wide, and
     * the sampler lives here, not in upstream's Multidiscrete. */
    eval->net = calloc(1, sizeof(PufferNet));
    if (!eval->net) { free(eval->weights); free(eval); return NULL; }
    eval->net->num_agents = batch;
    if (use_set) {
        eval->set_encoder = bopl_set_create(eval->weights, batch, hidden);
        if (!eval->set_encoder) { free(eval->net); free(eval->weights); free(eval); return NULL; }
    } else {
        eval->net->obs = calloc((size_t)batch * observations, sizeof(float));
        eval->net->encoder = make_linear(eval->weights, batch, observations, hidden);
    }
    eval->net->decoder = make_linear(eval->weights, batch, hidden, width + 1);
    eval->net->mingru = make_mingru(eval->weights, batch, hidden, layers);
    eval->state_size = states;
    return eval;
}

/* Policy v4 / Native v5 (bopl_v4_eval.h): observations are obs_stride wide
 * (BOPL4_OBS_SIZE or BOPL4_OBS_TOTAL); shape holds 8 (v4) or 13 (v5) ints:
 * [set_dim, set_inner, flat_dim, ffn_dim, critic_dim, critic_privileged,
 * critic_detach, mean_pool, ent_attn, pre_ffn_dim, critic_bins, belief_aux, geo_ext]. */
void *bopl_policy_eval_create_v4_ext(const float *data, size_t count, int batch, int hidden, int layers,
                                     int aim_fourier, int aim_ar, const int *shape, int n_shape, int obs_stride) {
    if (!data || batch < 1 || hidden < 8 || hidden % 8 || layers < 1 || !shape || (n_shape != 8 && n_shape != 13)) return NULL;
    if (aim_fourier < 0 || aim_fourier > BOPL_AIM_MAX_HARMONICS || aim_ar < 0 || aim_ar > 1) return NULL;
    BoplV4Shape v4_shape = {
        shape[0], shape[1], shape[2], shape[3], shape[4], shape[5], shape[6], shape[7],
        n_shape >= 13 ? shape[8] : 0, n_shape >= 13 ? shape[9] : 0, n_shape >= 13 ? shape[10] : 0,
        n_shape >= 13 ? shape[11] : 0, n_shape >= 13 ? shape[12] : 0
    };
    if (!bopl_v4_shape_valid(&v4_shape)) return NULL;
    int min_stride = v4_shape.geo_ext ? BOPL4_OBS_TOTAL : BOPL4_OBS_SIZE;
    if (obs_stride < min_stride) return NULL;
    int width = bopl_decoder_logits(aim_fourier, aim_ar);
    size_t expected = bopl_v4_weight_count(&v4_shape, hidden, width) + (size_t)layers * 3 * hidden * hidden;
    size_t states = (size_t)layers * batch * hidden;
    if (count != expected || count > INT_MAX - 7 || states > INT_MAX / 3
        || (size_t)batch * obs_stride > INT_MAX || (size_t)batch * (width + 1) > INT_MAX)
        return NULL;
    for (size_t i = 0; i < count; i++) if (!isfinite(data[i])) return NULL;
    BoplPolicyEval *eval = calloc(1, sizeof(*eval));
    if (!eval) return NULL;
    eval->weights = calloc(1, sizeof(Weights) + (count + 7) * sizeof(float));
    if (!eval->weights) { free(eval); return NULL; }
    eval->weights->data = (float *)(eval->weights + 1);
    eval->weights->size = (int)count + 7;
    memcpy(eval->weights->data, data, count * sizeof(float));
    eval->aim_fourier = aim_fourier; eval->aim_ar = aim_ar; eval->width = width;
    eval->net = calloc(1, sizeof(PufferNet));
    eval->v4 = bopl_v4_create(eval->weights, batch, hidden, width, &v4_shape);
    if (!eval->net || !eval->v4) { bopl_v4_free(eval->v4); free(eval->net); free(eval->weights); free(eval); return NULL; }
    eval->v4->obs_stride = obs_stride;
    eval->net->num_agents = batch;
    bopl_v4_read_decoder(eval->v4, eval->weights);
    eval->net->mingru = make_mingru(eval->weights, batch, hidden, layers);   /* the dump is encoder, decoder, recurrent core, as for v3 */
    if (eval->weights->idx != (int)count) { bopl_policy_eval_close(eval); return NULL; }
    eval->state_size = states;
    return eval;
}
void *bopl_policy_eval_create_v4(const float *data, size_t count, int batch, int hidden, int layers,
                                 int aim_fourier, int aim_ar, const int *shape) {
    return bopl_policy_eval_create_v4_ext(data, count, batch, hidden, layers, aim_fourier, aim_ar, shape, 8, BOPL4_OBS_SIZE);
}
int bopl_policy_eval_is_v4(void *handle) { return handle && ((BoplPolicyEval *)handle)->v4 != NULL; }

void *bopl_policy_eval_create(const float *data, size_t count,
                            int batch, int observations, int hidden, int layers) {
    return bopl_policy_eval_create_aim(data, count, batch, observations, hidden, layers, 0, 0, 0);
}

void *bopl_policy_eval_create_set(const float *data, size_t count,
                                int batch, int observations, int hidden, int layers) {
    return bopl_policy_eval_create_aim(data, count, batch, observations, hidden, layers, 1, 0, 0);
}

int bopl_policy_eval_width(void *handle) { return handle ? ((BoplPolicyEval *)handle)->width : -1; }
int bopl_policy_eval_aim_fourier(void *handle) { return handle ? ((BoplPolicyEval *)handle)->aim_fourier : -1; }
int bopl_policy_eval_aim_ar(void *handle) { return handle ? ((BoplPolicyEval *)handle)->aim_ar : -1; }

/* Upstream mingru() with each layer's projection from its transposed copy
 * (bopl_v4_matvec_t: same sums, bit-identical) and the same gate arithmetic. */
static void bopl_mingru_fast(MinGRU *layer, float **transposed, float *input) {
    int B = layer->batch_size, H = layer->hidden_size;
    float *x = input;
    for (int l = 0; l < layer->num_layers; l++) {
        float *state_l = layer->state + l * B * H;
        float *combined = layer->proj[l]->output;
        for (int b = 0; b < B; b++)
            bopl_v4_matvec_t(combined + b * 3 * H, transposed[l], x + b * H, 3 * H, H);
        for (int b = 0; b < B; b++) {
            float *cb = combined + b * 3 * H, *sb = state_l + b * H, *xb = x + b * H, *ob = layer->output + b * H;
            for (int h = 0; h < H; h++) {
                float hidden = cb[h], gate = cb[H + h], hw = cb[2*H + h], s = sb[h];
                float gate_s = _sigmoid(gate);
                float h_tilde = (hidden >= 0.0f) ? hidden + 0.5f : _sigmoid(hidden);
                float mingru_out = s + gate_s * (h_tilde - s);
                float hw_s = _sigmoid(hw);
                ob[h] = hw_s * mingru_out + (1.0f - hw_s) * xb[h];
                sb[h] = mingru_out;
            }
        }
        x = layer->output;
    }
}

/* Evaluation fast path, bit-identical rows: transposed copies of the MinGRU and v4
 * matrices (bopl_v4_matvec_t), and with skip_value the v4 critic is not run (the
 * value column is 0). Never enabled by the in-game agent or the research library's
 * search, which keep the original loops. 0 on success. */
int bopl_policy_eval_fast(void *handle, int skip_value) {
#ifdef __FAST_MATH__
    (void)handle; (void)skip_value;
    return -1;
#endif
    BoplPolicyEval *eval = handle;
    MinGRU *m = eval->net->mingru;
    if (!eval->mingru_t) {
        float **t = calloc(m->num_layers, sizeof(float *));
        if (!t) return -1;
        for (int l = 0; l < m->num_layers; l++) {
            t[l] = bopl_v4_transpose(m->proj[l]->weights, 3 * m->hidden_size, m->hidden_size);
            if (!t[l]) { for (int k = 0; k < l; k++) free(t[k]); free(t); return -1; }
        }
        eval->mingru_t = t;
    }
    return eval->v4 ? bopl_v4_fast(eval->v4, skip_value) : 0;
}

/* rows: (batch, width + 1) raw decoder rows. */
void bopl_policy_eval_step_raw(void *handle, float *observations, const float *state,
                               float *rows, float *next_state) {
    BoplPolicyEval *eval = handle;
    PufferNet *net = eval->net;
    memcpy(net->mingru->state, state, eval->state_size * sizeof(float));
    float *encoded;
    if (eval->v4) {
        encoded = bopl_v4_encode(eval->v4, observations);
        if (eval->mingru_t) bopl_mingru_fast(net->mingru, eval->mingru_t, encoded);
        else mingru(net->mingru, encoded);
        bopl_v4_decode(eval->v4, net->mingru->output, observations, rows);
        memcpy(next_state, net->mingru->state, eval->state_size * sizeof(float));
        return;
    }
    if (eval->set_encoder) {
        encoded = bopl_set_forward(eval->set_encoder, observations);
    } else {
        linear(net->encoder, observations);
        encoded = net->encoder->output;
    }
    if (eval->mingru_t) bopl_mingru_fast(net->mingru, eval->mingru_t, encoded);
    else mingru(net->mingru, encoded);
    linear(net->decoder, net->mingru->output);
    memcpy(rows, net->decoder->output, (size_t)net->num_agents * (eval->width + 1) * sizeof(float));
    memcpy(next_state, net->mingru->state, eval->state_size * sizeof(float));
}

/* The BOPL_LOGITS game logits then the value of every row, for the row's
 * button combo (buttons[b], ignored unless the aim head is autoregressive). */
void bopl_policy_eval_game_logits(void *handle, const float *rows, const int *buttons, float *out) {
    BoplPolicyEval *eval = handle;
    int stride = eval->width + 1;
    for (int b = 0; b < eval->net->num_agents; b++) {
        const float *row = rows + (size_t)b * stride;
        int combo = buttons ? buttons[b] : 0;
        if (combo < 0 || combo >= BOPL_ACT_BUTTONS) combo = 0;
        bopl_aim_game_logits(row, eval->aim_fourier, eval->aim_ar, combo, out + (size_t)b * BOPL_DECODER);
        out[(size_t)b * BOPL_DECODER + BOPL_LOGITS] = row[eval->width];
    }
}

/* Raw logits for button combo 0 (the only combo when not autoregressive) so
 * the evaluator owns sampling and its seeded RNG. */
void bopl_policy_eval_step(void *handle, float *observations, const float *state,
                          float *logits_and_value, float *next_state) {
    BoplPolicyEval *eval = handle;
    float *rows = malloc((size_t)eval->net->num_agents * (eval->width + 1) * sizeof(float));
    bopl_policy_eval_step_raw(handle, observations, state, rows, next_state);
    bopl_policy_eval_game_logits(handle, rows, NULL, logits_and_value);
    free(rows);
}

void bopl_policy_eval_close(void *handle) {
    if (!handle) return;
    BoplPolicyEval *eval = handle;
    if (eval->mingru_t) {
        for (int l = 0; l < eval->net->mingru->num_layers; l++) free(eval->mingru_t[l]);
        free(eval->mingru_t);
    }
    if (eval->v4) {
        free_puffernet(eval->net);   /* encoder / decoder / obs are NULL here (free(NULL) is fine) */
        bopl_v4_free(eval->v4);
    } else {
        free_puffernet(eval->net);
        bopl_set_free(eval->set_encoder);
    }
    free(eval->weights);
    free(eval);
}
