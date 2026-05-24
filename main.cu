// main.cu
//
// End-to-end test for the FlashAttention-1 forward pass.
//
//   1. Allocate Q, K, V on host with deterministic random values.
//   2. Copy to device, run our flash_attention_v1_forward kernel.
//   3. Compute a brute-force reference attention on the CPU.
//   4. Compare max-abs and mean-abs error per tensor — both should be tiny
//      (< 1e-4) because both paths do the same math in float32, just with
//      different summation orders.
//   5. Also time the GPU kernel over a few warmup + measured runs.
//
// Compile with `make`. Run with `./flash_attention_test`.

#include "flash_attention.h"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

// ----------------------------------------------------------------------------
// Tiny CUDA error helper.
// ----------------------------------------------------------------------------
#define CUDA_CHECK(expr)                                                   \
    do {                                                                   \
        cudaError_t _err = (expr);                                         \
        if (_err != cudaSuccess) {                                         \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n",              \
                         __FILE__, __LINE__, cudaGetErrorString(_err));    \
            std::exit(1);                                                  \
        }                                                                  \
    } while (0)

// ----------------------------------------------------------------------------
// Brute-force CPU reference attention.
//
// O = softmax(Q K^T * scale, axis=-1) @ V
//
// Implemented straightforwardly with a numerically-stable softmax (subtract
// the row max before exponentiating). This is what we expect FlashAttention
// to match — to within rounding error.
// ----------------------------------------------------------------------------
static void reference_attention_cpu(
    const std::vector<float>& Q,
    const std::vector<float>& K,
    const std::vector<float>& V,
    std::vector<float>&       O,
    int B, int H, int N, int d,
    float softmax_scale)
{
    O.assign(static_cast<size_t>(B) * H * N * d, 0.0f);

    // S[i, j] and P[i, j] scratch for one (batch, head) at a time.
    std::vector<float> S(static_cast<size_t>(N) * N);

    for (int b = 0; b < B; ++b) {
        for (int h = 0; h < H; ++h) {
            const size_t bh_off = (static_cast<size_t>(b) * H + h) * N * d;
            const float* Qp = Q.data() + bh_off;
            const float* Kp = K.data() + bh_off;
            const float* Vp = V.data() + bh_off;
            float*       Op = O.data() + bh_off;

            // S = (Q K^T) * scale
            for (int i = 0; i < N; ++i) {
                for (int j = 0; j < N; ++j) {
                    float acc = 0.0f;
                    for (int k = 0; k < d; ++k) {
                        acc += Qp[i * d + k] * Kp[j * d + k];
                    }
                    S[i * N + j] = acc * softmax_scale;
                }
            }

            // P = softmax(S, axis=-1), then O[i, :] = sum_j P[i, j] * V[j, :]
            for (int i = 0; i < N; ++i) {
                // Stable softmax: subtract row max, exp, normalize.
                float m = -INFINITY;
                for (int j = 0; j < N; ++j) {
                    if (S[i * N + j] > m) m = S[i * N + j];
                }
                float l = 0.0f;
                for (int j = 0; j < N; ++j) {
                    const float p = std::exp(S[i * N + j] - m);
                    S[i * N + j] = p;
                    l += p;
                }
                const float inv_l = 1.0f / l;
                for (int j = 0; j < N; ++j) S[i * N + j] *= inv_l;

                // O[i, k] = sum_j P[i, j] * V[j, k]
                for (int k = 0; k < d; ++k) {
                    float acc = 0.0f;
                    for (int j = 0; j < N; ++j) {
                        acc += S[i * N + j] * Vp[j * d + k];
                    }
                    Op[i * d + k] = acc;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Compare two tensors elementwise.
// ----------------------------------------------------------------------------
struct DiffStats {
    float max_abs;
    double mean_abs;
};

static DiffStats compare(const std::vector<float>& a,
                         const std::vector<float>& b)
{
    DiffStats s{0.0f, 0.0};
    const size_t n = a.size();
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float diff = std::fabs(a[i] - b[i]);
        if (diff > s.max_abs) s.max_abs = diff;
        sum += diff;
    }
    s.mean_abs = sum / static_cast<double>(n);
    return s;
}

// ----------------------------------------------------------------------------
// Run one configuration end-to-end.
// ----------------------------------------------------------------------------
static int run_case(int B, int H, int N, int d, uint32_t seed)
{
    std::printf("\n=== B=%d H=%d N=%d d=%d (seed=%u) ===\n", B, H, N, d, seed);

    const size_t numel = static_cast<size_t>(B) * H * N * d;
    const size_t bytes = numel * sizeof(float);

    // Host buffers.
    std::vector<float> h_Q(numel), h_K(numel), h_V(numel);
    std::vector<float> h_O_ref(numel), h_O_gpu(numel);

    // Fill with deterministic Gaussian-ish noise (uniform in [-1, 1]).
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < numel; ++i) h_Q[i] = dist(rng);
    for (size_t i = 0; i < numel; ++i) h_K[i] = dist(rng);
    for (size_t i = 0; i < numel; ++i) h_V[i] = dist(rng);

    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(d));

    // -------- CPU reference --------
    reference_attention_cpu(h_Q, h_K, h_V, h_O_ref, B, H, N, d, softmax_scale);

    // -------- GPU FlashAttention --------
    float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_O = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Q, bytes));
    CUDA_CHECK(cudaMalloc(&d_K, bytes));
    CUDA_CHECK(cudaMalloc(&d_V, bytes));
    CUDA_CHECK(cudaMalloc(&d_O, bytes));

    CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_O, 0, bytes));

    // Warmup.
    for (int i = 0; i < 3; ++i) {
        CUDA_CHECK(flash_attention_v1_forward(
            d_Q, d_K, d_V, d_O, B, H, N, d, softmax_scale));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Timed runs.
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    const int n_runs = 10;
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < n_runs; ++i) {
        CUDA_CHECK(flash_attention_v1_forward(
            d_Q, d_K, d_V, d_O, B, H, N, d, softmax_scale));
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    const float per_run_ms = ms / static_cast<float>(n_runs);

    CUDA_CHECK(cudaMemcpy(h_O_gpu.data(), d_O, bytes, cudaMemcpyDeviceToHost));

    // -------- Compare --------
    const DiffStats s = compare(h_O_ref, h_O_gpu);
    const float tol = 1e-4f;
    const bool pass = s.max_abs < tol;

    std::printf("  GPU kernel time: %.3f ms / run\n", per_run_ms);
    std::printf("  max-abs err: %.3e   mean-abs err: %.3e   tol: %.0e  ->  %s\n",
                s.max_abs, s.mean_abs, tol, pass ? "PASS" : "FAIL");

    cudaFree(d_Q);
    cudaFree(d_K);
    cudaFree(d_V);
    cudaFree(d_O);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return pass ? 0 : 1;
}

// ----------------------------------------------------------------------------
// Drive a handful of shapes, including non-multiples of the tile size to
// exercise the masked-edge code paths.
// ----------------------------------------------------------------------------
int main(int argc, char** argv)
{
    int device = 0;
    if (argc > 1) device = std::atoi(argv[1]);
    CUDA_CHECK(cudaSetDevice(device));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::printf("Running on GPU %d: %s (CC %d.%d)\n",
                device, prop.name, prop.major, prop.minor);

    int failures = 0;

    // Tile-aligned cases.
    failures += run_case(/*B=*/1, /*H=*/1,  /*N=*/64,   /*d=*/64,  42);
    failures += run_case(/*B=*/2, /*H=*/4,  /*N=*/128,  /*d=*/64,  123);
    failures += run_case(/*B=*/1, /*H=*/8,  /*N=*/256,  /*d=*/64,  7);

    // Non-multiple-of-tile cases (exercise mask-and-pad logic).
    failures += run_case(/*B=*/1, /*H=*/2,  /*N=*/100,  /*d=*/64,  99);
    failures += run_case(/*B=*/1, /*H=*/1,  /*N=*/17,   /*d=*/32,  1);
    failures += run_case(/*B=*/2, /*H=*/2,  /*N=*/300,  /*d=*/64,  314);

    // Bigger head dim — still under the 48 KB shmem cap.
    failures += run_case(/*B=*/1, /*H=*/2,  /*N=*/128,  /*d=*/128, 2026);

    std::printf("\n%s — %d failure%s\n",
                failures == 0 ? "ALL CASES PASSED" : "SOME CASES FAILED",
                failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
