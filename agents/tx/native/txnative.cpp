// Native Transformer forward pass for PPO collectors (tx.native loads it with ctypes).
//
// Adapted from ptcg-population-rl (Apache-2.0, commit 35707d6):
// src/agents/dragapult/transformer/cpp/{numeric,kernels,fast_model}.h. The
// encoder/head equations and the AVX2 kernels are upstream's. Changes (see
// NOTICE.md): up to 255 tokens (upstream 120); float32 token rows in, instead
// of vector<vector<double>>; scratch owned by each model instead of large
// thread-locals (this library is dlopen'd); a C interface; hidden states, keys
// and biases are returned at the original token positions so NumPy code can
// hold them between the encoder pass and each pointer query. The matrix
// kernel is new: a register-blocked 6-token x 16-output AVX2 tile over
// weights transposed once at load (upstream's 8-token kernel was bound by
// FMA latency, ~8 GFLOP/s here); upstream's OpenBLAS path is dropped (no gain
// at these sizes, and NumPy ships an ILP64 build).
//
// Backend: TX_NATIVE_BACKEND = auto | avx2 | scalar (default auto: AVX2
// kernels when the CPU has AVX2+FMA, otherwise scalar loops).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <dlfcn.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace txn {

constexpr int N = 256, D = 128, FF = 256, MAX_TOKENS = 255, WIDTH = 198;

// ---- numeric (upstream numeric.h) -----------------------------------------

inline std::string requested_backend() {
    const char* p = std::getenv("TX_NATIVE_BACKEND");
    const std::string name = p ? p : "auto";
    if (name != "auto" && name != "scalar" && name != "avx2")
        throw std::runtime_error("Unknown TX_NATIVE_BACKEND");
    return name;
}
inline bool has_avx2() {
#if defined(__x86_64__) || defined(__i386__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}
inline bool use_avx2() {
    static const bool enabled = [] {
        auto name = requested_backend();
        if (name == "avx2" && !has_avx2()) throw std::runtime_error("AVX2/FMA unavailable");
        return name != "scalar" && has_avx2();
    }();
    return enabled;
}
#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2,fma"))) inline float avx_dot(const float* a, const float* b, int n) {
    __m256 sum = _mm256_setzero_ps(); int i = 0;
    for (; i + 8 <= n; i += 8) sum = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), sum);
    alignas(32) float lanes[8]; _mm256_store_ps(lanes, sum);
    float result = 0; for (float v : lanes) result += v; for (; i < n; ++i) result += a[i] * b[i];
    return result;
}
__attribute__((target("avx2,fma"))) inline void avx_axpy(float c, const float* x, float* y, int n) {
    __m256 coefficient = _mm256_set1_ps(c); int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(coefficient, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    for (; i < n; ++i) y[i] += c * x[i];
}
#endif
inline float dot(const float* a, const float* b, int n) {
#if defined(__x86_64__) || defined(__i386__)
    if (use_avx2()) return avx_dot(a, b, n);
#endif
    float sum = 0; for (int i = 0; i < n; ++i) sum += a[i] * b[i]; return sum;
}
inline void axpy(float c, const float* x, float* y, int n) {
#if defined(__x86_64__) || defined(__i386__)
    if (use_avx2()) { avx_axpy(c, x, y, n); return; }
#endif
    for (int i = 0; i < n; ++i) y[i] += c * x[i];
}

// ---- kernels (upstream kernels.h) -----------------------------------------

#if defined(__x86_64__) || defined(__i386__)
struct VectorMath {
    void* erf = nullptr; void* exp = nullptr;
    VectorMath() {
        void* library = dlopen("libmvec.so.1", RTLD_NOW | RTLD_LOCAL);
        if (library) { erf = dlsym(library, "_ZGVdN8v_erff"); exp = dlsym(library, "_ZGVdN8v_expf"); }
    }
};
inline const VectorMath& vector_math() { static VectorMath m; return m; }

// C[n x out] = A[n x in] . Wt[in x out], `out` a multiple of 16: tiles of
// R tokens x 16 outputs held in 2R accumulators (R = 6 uses 12 of the 16 ymm
// registers), one broadcast per token and two weight loads per k.
template <int R>
__attribute__((target("avx2,fma"))) inline void tile_avx(
    const float* a, int in, const float* wt, int out, float* c, int j0) {
    __m256 acc[R][2];
    for (int r = 0; r < R; ++r) { acc[r][0] = _mm256_setzero_ps(); acc[r][1] = _mm256_setzero_ps(); }
    for (int k = 0; k < in; ++k) {
        const __m256 w0 = _mm256_loadu_ps(wt + k * out + j0), w1 = _mm256_loadu_ps(wt + k * out + j0 + 8);
        for (int r = 0; r < R; ++r) {
            const __m256 x = _mm256_set1_ps(a[r * in + k]);
            acc[r][0] = _mm256_fmadd_ps(x, w0, acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(x, w1, acc[r][1]);
        }
    }
    for (int r = 0; r < R; ++r) {
        _mm256_storeu_ps(c + r * out + j0, acc[r][0]);
        _mm256_storeu_ps(c + r * out + j0 + 8, acc[r][1]);
    }
}
__attribute__((target("avx2,fma"))) inline void gemm_avx(
    const float* a, float* c, int n, int in, const float* wt, int out) {
    // Output blocks outermost: one block's weights (in x 16 floats, 8 KB at
    // in = 128) stay in L1 across every token tile.
    const int full = n - n % 6, rest = n % 6;
    for (int j = 0; j < out; j += 16) {
        for (int i = 0; i < full; i += 6) tile_avx<6>(a + i * in, in, wt, out, c + i * out, j);
        const float* ar = a + full * in; float* cr = c + full * out;
        switch (rest) {
            case 5: tile_avx<5>(ar, in, wt, out, cr, j); break;
            case 4: tile_avx<4>(ar, in, wt, out, cr, j); break;
            case 3: tile_avx<3>(ar, in, wt, out, cr, j); break;
            case 2: tile_avx<2>(ar, in, wt, out, cr, j); break;
            case 1: tile_avx<1>(ar, in, wt, out, cr, j); break;
            default: break;
        }
    }
}
__attribute__((target("avx2,fma"))) inline void post_avx(float* x, const float* bias, int width, bool gelu) {
    using VecFunction = __m256 (*)(__m256);
    auto erf = reinterpret_cast<VecFunction>(vector_math().erf);
    const __m256 half = _mm256_set1_ps(.5f), one = _mm256_set1_ps(1.f), scale = _mm256_set1_ps(.7071067811865475f);
    int j = 0;
    for (; j + 8 <= width; j += 8) {
        __m256 v = _mm256_add_ps(_mm256_loadu_ps(x + j), _mm256_loadu_ps(bias + j));
        if (gelu && erf) v = _mm256_mul_ps(_mm256_mul_ps(half, v), _mm256_add_ps(one, erf(_mm256_mul_ps(v, scale))));
        _mm256_storeu_ps(x + j, v);
        if (gelu && !erf)
            for (int k = 0; k < 8; ++k) x[j + k] = .5f * x[j + k] * (1.f + std::erf(x[j + k] * .7071067811865475f));
    }
    for (; j < width; ++j) { x[j] += bias[j]; if (gelu) x[j] = .5f * x[j] * (1.f + std::erf(x[j] * .7071067811865475f)); }
}
__attribute__((target("avx2,fma"))) inline void norm_avx(const float* x, float* out, const float* weight, const float* bias) {
    __m256 sum = _mm256_setzero_ps(); alignas(32) float lanes[8];
    for (int j = 0; j < 128; j += 8) sum = _mm256_add_ps(sum, _mm256_loadu_ps(x + j));
    _mm256_store_ps(lanes, sum); double mean = 0; for (float v : lanes) mean += v; mean /= 128;
    __m256 m = _mm256_set1_ps(mean), squared = _mm256_setzero_ps();
    for (int j = 0; j < 128; j += 8) { auto d = _mm256_sub_ps(_mm256_loadu_ps(x + j), m); squared = _mm256_fmadd_ps(d, d, squared); }
    _mm256_store_ps(lanes, squared); double variance = 0; for (float v : lanes) variance += v;
    auto scale = _mm256_set1_ps(1 / std::sqrt(variance / 128 + 1e-5));
    for (int j = 0; j < 128; j += 8)
        _mm256_storeu_ps(out + j, _mm256_fmadd_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + j), m), scale),
                                                  _mm256_loadu_ps(weight + j), _mm256_loadu_ps(bias + j)));
}
// x has capacity rounded up to 8.
__attribute__((target("avx2,fma"))) inline void softmax_avx(float* x, int n) {
    using VecFunction = __m256 (*)(__m256); auto exp = reinterpret_cast<VecFunction>(vector_math().exp);
    float maximum = *std::max_element(x, x + n); int padded = (n + 7) & ~7;
    for (int i = n; i < padded; ++i) x[i] = -std::numeric_limits<float>::infinity();
    __m256 shift = _mm256_set1_ps(maximum);
    if (exp) for (int i = 0; i < padded; i += 8) _mm256_storeu_ps(x + i, exp(_mm256_sub_ps(_mm256_loadu_ps(x + i), shift)));
    else for (int i = 0; i < n; ++i) x[i] = std::exp(x[i] - maximum);
    double sum = 0; for (int i = 0; i < n; ++i) sum += x[i];
    auto inverse = _mm256_set1_ps(1 / sum);
    for (int i = 0; i < padded; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), inverse));
}
__attribute__((target("avx2,fma"))) inline void attention_avx(const float* qkv, float* output, float* probabilities, int n) {
    for (int head = 0; head < 4; ++head) for (int i = 0; i < n; ++i) {
        const float* q = qkv + i * 3 * D + head * 32;
        __m256 q0 = _mm256_loadu_ps(q), q1 = _mm256_loadu_ps(q + 8), q2 = _mm256_loadu_ps(q + 16), q3 = _mm256_loadu_ps(q + 24);
        for (int j = 0; j < n; ++j) {
            const float* k = qkv + j * 3 * D + D + head * 32;
            auto a = _mm256_fmadd_ps(q1, _mm256_loadu_ps(k + 8), _mm256_mul_ps(q0, _mm256_loadu_ps(k)));
            auto b = _mm256_fmadd_ps(q3, _mm256_loadu_ps(k + 24), _mm256_mul_ps(q2, _mm256_loadu_ps(k + 16)));
            auto sum = _mm256_add_ps(a, b);
            auto halves = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
            halves = _mm_hadd_ps(halves, halves); halves = _mm_hadd_ps(halves, halves);
            probabilities[j] = _mm_cvtss_f32(halves) * .1767766952966369f;
        }
        softmax_avx(probabilities, n);
        __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
        for (int j = 0; j < n; ++j) {
            const float* v = qkv + j * 3 * D + 2 * D + head * 32; auto p = _mm256_set1_ps(probabilities[j]);
            a = _mm256_fmadd_ps(p, _mm256_loadu_ps(v), a); b = _mm256_fmadd_ps(p, _mm256_loadu_ps(v + 8), b);
            c = _mm256_fmadd_ps(p, _mm256_loadu_ps(v + 16), c); d = _mm256_fmadd_ps(p, _mm256_loadu_ps(v + 24), d);
        }
        float* out = output + i * D + head * 32;
        _mm256_storeu_ps(out, a); _mm256_storeu_ps(out + 8, b); _mm256_storeu_ps(out + 16, c); _mm256_storeu_ps(out + 24, d);
    }
}
#endif
inline void post(float* x, const float* bias, int width, bool gelu) {
#if defined(__x86_64__) || defined(__i386__)
    if (use_avx2()) { post_avx(x, bias, width, gelu); return; }
#endif
    for (int j = 0; j < width; ++j) { x[j] += bias[j]; if (gelu) x[j] = .5f * x[j] * (1.f + std::erf(x[j] * .7071067811865475f)); }
}
inline void norm(const float* x, float* out, const float* weight, const float* bias) {
#if defined(__x86_64__) || defined(__i386__)
    if (use_avx2()) { norm_avx(x, out, weight, bias); return; }
#endif
    double mean = 0, variance = 0; for (int j = 0; j < 128; ++j) mean += x[j]; mean /= 128;
    for (int j = 0; j < 128; ++j) variance += (x[j] - mean) * (x[j] - mean);
    double inverse = 1 / std::sqrt(variance / 128 + 1e-5);
    for (int j = 0; j < 128; ++j) out[j] = (x[j] - mean) * inverse * weight[j] + bias[j];
}
inline void softmax(float* x, int n) {
#if defined(__x86_64__) || defined(__i386__)
    if (use_avx2()) { softmax_avx(x, n); return; }
#endif
    float maximum = *std::max_element(x, x + n); double sum = 0;
    for (int i = 0; i < n; ++i) { x[i] = std::exp(x[i] - maximum); sum += x[i]; }
    for (int i = 0; i < n; ++i) x[i] /= sum;
}

// ---- model (upstream fast_model.h) ----------------------------------------

template <class T> struct Aligned {
    T* p = nullptr;
    explicit Aligned(size_t n) {
        p = static_cast<T*>(std::aligned_alloc(64, ((n * sizeof(T) + 63) / 64) * 64));
        if (!p) throw std::bad_alloc();
        std::memset(p, 0, n * sizeof(T));
    }
    ~Aligned() { std::free(p); }
    Aligned(const Aligned&) = delete; Aligned& operator=(const Aligned&) = delete;
};

class Model {
    // weight: torch layout [output x input]; wt: its transpose [input x output].
    struct Dense { const float* weight; const float* bias; int input, output; const float* wt; };
    std::vector<std::unique_ptr<float[]>> transposes_;
    struct Norm { const float* weight; const float* bias; };
    struct Stem { Dense first, second; Norm norm; };
    struct Block { Norm first, second; Dense qkv, out, ff1, ff2; };
    std::array<Stem, 4> stems; std::array<Block, 6> blocks;
    Norm final_norm; Dense query, key, bias, value1, value2, delta;
    const float *embedding, *types, *stop, *steps;
    // Scratch (one model is used by one thread at a time).
    Aligned<float> x_{N * D}, normalized_{N * D}, qkv_{N * 3 * D}, attention_{N * D}, temp_{N * D},
        ff_{N * FF}, stem_input_{N * 144}, stem_hidden_{N * D}, stem_output_{N * D}, results_{N * 32},
        probabilities_{N + 8}, q_{D}, v_{D}, hidden_{N * D}, keys_{N * D}, biases_{N};

    void linear(const float* input, float* output, int n, const Dense& layer, bool gelu = false) {
#if defined(__x86_64__) || defined(__i386__)
        if (use_avx2() && layer.output % 16 == 0) gemm_avx(input, output, n, layer.input, layer.wt, layer.output);
        else
#endif
        for (int i = 0; i < n; ++i) for (int j = 0; j < layer.output; ++j)
            output[i * layer.output + j] = dot(input + i * layer.input, layer.weight + j * layer.input, layer.input);
        for (int i = 0; i < n; ++i) post(output + i * layer.output, layer.bias, layer.output, gelu);
    }
    void normalize(const float* x, float* y, int n, Norm nm) {
        for (int i = 0; i < n; ++i) norm(x + i * D, y + i * D, nm.weight, nm.bias);
    }

public:
    explicit Model(const std::map<std::string, std::pair<const float*, int64_t>>& params) {
        auto param = [&](const std::string& name, int64_t size) {
            auto it = params.find(name);
            if (it == params.end()) throw std::runtime_error("missing tensor " + name);
            if (it->second.second != size) throw std::runtime_error("tensor " + name + " has the wrong size");
            return it->second.first;
        };
        auto dense = [&](const std::string& name, int input, int output) {
            const float* w = param(name + ".weight", int64_t(input) * output);
            std::unique_ptr<float[]> t(new float[size_t(input) * output]);
            for (int o = 0; o < output; ++o) for (int i = 0; i < input; ++i) t[size_t(i) * output + o] = w[size_t(o) * input + i];
            transposes_.push_back(std::move(t));
            return Dense{w, param(name + ".bias", output), input, output, transposes_.back().get()};
        };
        auto norm_of = [&](const std::string& name) { return Norm{param(name + ".weight", D), param(name + ".bias", D)}; };
        std::array<std::string, 4> names{"global_stem", "board_stem", "zone_stem", "option_stem"};
        std::array<int, 4> widths{128, 144, 64, 144};
        for (int i = 0; i < 4; ++i)
            stems[i] = {dense(names[i] + ".linear1", widths[i], D), dense(names[i] + ".linear2", D, D), norm_of(names[i] + ".norm")};
        for (int i = 0; i < 6; ++i) {
            std::string p = "blocks." + std::to_string(i) + ".";
            blocks[i] = {norm_of(p + "norm1"), norm_of(p + "norm2"), dense(p + "qkv", D, 3 * D), dense(p + "out", D, D),
                         dense(p + "ff1", D, FF), dense(p + "ff2", FF, D)};
        }
        final_norm = norm_of("norm"); query = dense("policy_query", D, D); key = dense("policy_key", D, D);
        bias = dense("policy_bias", D, 1); value1 = dense("value1", D, 96); value2 = dense("value2", 96, 51);
        delta = dense("result_delta", 32, D);
        embedding = param("deck_embedding.weight", 32 * 16); types = param("token_type.weight", 5 * D);
        stop = param("stop", D); steps = param("step_embedding.weight", 6 * D);
    }

    // Encoder pass over `n` token rows of width 198. Writes hidden states and
    // pointer keys/biases at the original row positions (zero for invalid
    // rows), and the expected Value.
    void encode(const float* raw, int n, float* hidden_out, float* keys_out, float* biases_out, double* value_out) {
        if (n < 20 || n > MAX_TOKENS) throw std::runtime_error("Invalid token count");
        std::array<int, N> positions, kinds;
        int size = 0;
        for (int r = 0; r < n; ++r) {
            const float* row = raw + r * WIDTH;
            for (int c = 0; c < WIDTH; ++c) if (!std::isfinite(row[c])) throw std::runtime_error("Non-finite token");
            if (!row[0]) continue;
            if (row[1] < 0 || row[1] > 4 || row[1] != std::floor(row[1])) throw std::runtime_error("Invalid token kind");
            for (int c : {4, 5})
                if (row[c] < -1 || row[c] >= 32 || row[c] != std::floor(row[c])) throw std::runtime_error("Invalid deck slot");
            positions[size] = r; kinds[size] = int(row[1]); ++size;
        }
        if (!size || positions[0] != 0 || kinds[0] != 0) throw std::runtime_error("Missing Global token");
        float *x = x_.p, *results = results_.p;
        for (int kind = 0; kind < 4; ++kind) {
            std::array<int, N> indices; int count = 0; const auto& stem = stems[kind];
            for (int i = 0; i < size; ++i) if (kinds[i] == kind) {
                const float* row = raw + positions[i] * WIDTH;
                indices[count] = i; float* input = stem_input_.p + count * stem.first.input;
                int cursor = kind == 2 ? 48 : 96;
                for (int k = 0; k < cursor; ++k) input[k] = row[6 + k];
                auto identity = [&](int column) {
                    int slot = int(row[column]);
                    for (int k = 0; k < 16; ++k) input[cursor++] = slot < 0 ? 0.f : embedding[slot * 16 + k];
                };
                auto counts = [&](int column) {
                    for (int k = 0; k < 16; ++k) {
                        double sum = 0; for (int j = 0; j < 32; ++j) sum += row[column + j] * embedding[j * 16 + k];
                        input[cursor++] = float(sum);
                    }
                };
                if (kind == 0) { identity(4); identity(5); }
                else if (kind == 1) { identity(4); counts(102); counts(134); }
                else if (kind == 2) counts(102);
                else { identity(4); for (int k = 0; k < 32; ++k) { input[cursor++] = row[166 + k]; results[count * 32 + k] = row[166 + k]; } }
                ++count;
            }
            if (!count) continue;
            linear(stem_input_.p, stem_hidden_.p, count, stem.first, true);
            linear(stem_hidden_.p, stem_output_.p, count, stem.second);
            normalize(stem_output_.p, stem_hidden_.p, count, stem.norm);
            if (kind == 3) linear(results, stem_output_.p, count, delta);
            for (int j = 0; j < count; ++j) for (int k = 0; k < D; ++k) {
                float v = stem_hidden_.p[j * D + k]; if (kind == 3) v += stem_output_.p[j * D + k];
                x[indices[j] * D + k] = v + types[kind * D + k];
            }
        }
        for (int i = 0; i < size; ++i) if (kinds[i] == 4) for (int k = 0; k < D; ++k) x[i * D + k] = stop[k] + types[4 * D + k];
        for (const auto& block : blocks) {
            normalize(x, normalized_.p, size, block.first); linear(normalized_.p, qkv_.p, size, block.qkv);
            std::fill_n(attention_.p, size * D, 0.f);
#if defined(__x86_64__) || defined(__i386__)
            if (use_avx2()) attention_avx(qkv_.p, attention_.p, probabilities_.p, size);
            else
#endif
            for (int head = 0; head < 4; ++head) for (int i = 0; i < size; ++i) {
                for (int j = 0; j < size; ++j)
                    probabilities_.p[j] = dot(qkv_.p + i * 3 * D + head * 32, qkv_.p + j * 3 * D + D + head * 32, 32) / std::sqrt(32.f);
                softmax(probabilities_.p, size);
                for (int j = 0; j < size; ++j) axpy(probabilities_.p[j], qkv_.p + j * 3 * D + 2 * D + head * 32, attention_.p + i * D + head * 32, 32);
            }
            linear(attention_.p, temp_.p, size, block.out); for (int j = 0; j < size * D; ++j) x[j] += temp_.p[j];
            normalize(x, normalized_.p, size, block.second); linear(normalized_.p, ff_.p, size, block.ff1, true);
            linear(ff_.p, temp_.p, size, block.ff2);
            for (int j = 0; j < size * D; ++j) x[j] += temp_.p[j];
        }
        normalize(x, hidden_.p, size, final_norm);
        linear(hidden_.p, keys_.p, size, key); linear(hidden_.p, biases_.p, size, bias);
        linear(hidden_.p, q_.p, 1, value1, true); linear(q_.p, v_.p, 1, value2);
        float maximum = *std::max_element(v_.p, v_.p + 51); double sum = 0, value = 0;
        for (int j = 0; j < 51; ++j) {
            double p = std::exp(double(v_.p[j]) - maximum); sum += p; value += p * double(float(-1. + 2. * j / 50.));
        }
        value /= sum;
        if (!std::isfinite(value)) throw std::runtime_error("Non-finite Value output");
        std::fill_n(hidden_out, n * D, 0.f); std::fill_n(keys_out, n * D, 0.f); std::fill_n(biases_out, n, 0.f);
        for (int i = 0; i < size; ++i) {
            std::memcpy(hidden_out + positions[i] * D, hidden_.p + i * D, D * sizeof(float));
            std::memcpy(keys_out + positions[i] * D, keys_.p + i * D, D * sizeof(float));
            biases_out[positions[i]] = biases_.p[i];
        }
        *value_out = value;
    }

    // Pointer logits for `raw` (the encoded rows with this query's legal and
    // selected flags): -inf for rows that are invalid or not legal.
    void decode(const float* raw, int n, const float* hidden, const float* keys, const float* biases, float* logits) {
        if (n < 20 || n > MAX_TOKENS) throw std::runtime_error("Invalid token count");
        int selected = 0; float* q = q_.p; std::fill_n(q, D, 0.f);
        for (int r = 0; r < n; ++r) {
            const float* row = raw + r * WIDTH;
            if (row[0] && row[3]) { ++selected; for (int k = 0; k < D; ++k) q[k] += hidden[r * D + k]; }
        }
        for (int k = 0; k < D; ++k) q[k] = (hidden[k] + q[k]) + steps[std::min(selected, 5) * D + k];
        linear(q, v_.p, 1, query);
        for (int r = 0; r < n; ++r) {
            const float* row = raw + r * WIDTH;
            logits[r] = -std::numeric_limits<float>::infinity();
            if (!row[0] || !row[2]) continue;
            double score = 0; for (int k = 0; k < D; ++k) score += double(keys[r * D + k]) * v_.p[k];
            logits[r] = float(score / std::sqrt(double(D)) + biases[r]);
            if (!std::isfinite(logits[r])) throw std::runtime_error("Non-finite policy output");
        }
    }
};

thread_local std::string last_error;

}  // namespace txn

extern "C" {

const char* txn_error() { return txn::last_error.c_str(); }

const char* txn_backend() {
    static std::string name;
    try {
        name = txn::use_avx2() ? "avx2" : "scalar";
    } catch (const std::exception& e) { txn::last_error = e.what(); name = "error"; }
    return name.c_str();
}

void* txn_create(const char** names, const float** data, const int64_t* sizes, int count) {
    try {
        std::map<std::string, std::pair<const float*, int64_t>> params;
        for (int i = 0; i < count; ++i) params[names[i]] = {data[i], sizes[i]};
        txn::use_avx2();  // validate TX_NATIVE_BACKEND up front
        return new txn::Model(params);
    } catch (const std::exception& e) { txn::last_error = e.what(); return nullptr; }
}

void txn_destroy(void* model) { delete static_cast<txn::Model*>(model); }

int txn_encode(void* model, const float* tokens, int n, float* hidden, float* keys, float* biases, double* value) {
    try { static_cast<txn::Model*>(model)->encode(tokens, n, hidden, keys, biases, value); return 0; }
    catch (const std::exception& e) { txn::last_error = e.what(); return 1; }
}

int txn_decode(void* model, const float* tokens, int n, const float* hidden, const float* keys,
               const float* biases, float* logits) {
    try { static_cast<txn::Model*>(model)->decode(tokens, n, hidden, keys, biases, logits); return 0; }
    catch (const std::exception& e) { txn::last_error = e.what(); return 1; }
}

}  // extern "C"
