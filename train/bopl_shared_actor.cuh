// Add a zero-initialized linear residual to the existing 16-way chord head
// and its conditional Fourier aim blocks. For each hidden coordinate,
// W_eff = W_independent + F V. F has orthonormal Walsh columns: jump and
// three slot signs, plus a common direction for aim (softmax cancels a
// common button bias). V gets its own Adam moments. Fold F delta_V into
// W_eff before the independent update; weight decay, EMA and checkpoints
// then work on ordinary weights. Clip in the original effective space.
// One thread owns all 16 chords for one (output channel, hidden coordinate).
__global__ void bopl_shared_actor(float* w, const precision_t* g, float* m, float* v,
        const float* t, const float* lr, float scale, const float* norm2, float max_norm,
        float b1, float b2, float eps, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 10 * width) return;
    bool button = i >= 9 * width;
    int base = button ? 144 * width + i % width : i;
    int stride = button ? width : 9 * width;
    float clip = fminf(max_norm / (sqrtf(*norm2) + 1e-6f), 1.0f);
    float rate = *lr * scale / (1.0f - powf(b1, *t));
    float bc2 = sqrtf(1.0f - powf(b2, *t));
    float d[5] = {};
    for (int c = 0; c < 16; ++c) {
        float grad = to_float(g[base + c * stride]) * clip * .25f;
        for (int k = 0; k < 4; ++k) d[k] += (c & (1 << k)) ? grad : -grad;
        d[4] += grad;
    }
    for (int k = 0; k < (button ? 4 : 5); ++k) {
        int j = k * 10 * width + i;
        float grad = d[k];
        m[j] = b1 * m[j] + (1.0f - b1) * grad;
        v[j] = b2 * v[j] + (1.0f - b2) * grad * grad;
        d[k] = rate * m[j] / (sqrtf(v[j]) / bc2 + eps);
    }
    for (int c = 0; c < 16; ++c) {
        float delta = button ? 0.0f : d[4];
        for (int k = 0; k < 4; ++k) delta += (c & (1 << k)) ? d[k] : -d[k];
        w[base + c * stride] -= .25f * delta;
    }
}
