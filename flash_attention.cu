// flash_attention.cu
//
// FlashAttention-1 forward pass — from scratch.
//
// This file implements Algorithm 1 from the FlashAttention paper
// (Dao et al., 2022, "FlashAttention: Fast and Memory-Efficient Exact
// Attention with IO-Awareness").
//
// ----------------------------------------------------------------------------
// THE MATH (single head, batch 1):
//
//   Given Q, K, V in R^{N x d},
//       S = Q K^T / sqrt(d)        in R^{N x N}
//       P = softmax(S, axis=-1)    in R^{N x N}
//       O = P V                    in R^{N x d}
//
// Naive implementations materialize S and P entirely in HBM (global memory).
// That's O(N^2) memory traffic which dominates runtime for long N.
//
// FlashAttention NEVER stores S or P globally. Instead it tiles Q into row
// blocks of size Br and K, V into row blocks of size Bc, then computes O one
// Q-tile at a time, streaming through K, V tiles in an outer loop.
//
// Inside that loop we use the "online softmax" recurrence: as we see new
// columns of S we keep a running max m and a running denominator l per row,
// and we rescale the partial output O the moment we see a larger max. This
// is mathematically exact — it computes the same softmax as the naive form,
// just incrementally.
//
// ----------------------------------------------------------------------------
// THE ONLINE SOFTMAX RECURRENCE (per Q-row, looped over K/V tiles j = 1..Tc):
//
//   m_i   = running max over all columns seen so far (init -inf)
//   l_i   = running sum of exp(s - m_i) over columns seen so far (init 0)
//   O_i   = running normalized output row (init 0)
//
//   For tile j with block scores s_ij[c] = (q_i . k_jc) * scale:
//       m_tilde = max over c of s_ij[c]            (block max)
//       p_tilde[c] = exp(s_ij[c] - m_tilde)        (numerically safe)
//       l_tilde = sum over c of p_tilde[c]
//
//       m_new = max(m_i, m_tilde)
//       alpha = exp(m_i     - m_new)               (downscale for old)
//       beta  = exp(m_tilde - m_new)               (downscale for new)
//       l_new = alpha * l_i + beta * l_tilde
//
//       O_new = (1/l_new) * ( l_i * alpha * O_i  +  beta * (p_tilde @ V_j) )
//
//       m_i, l_i, O_i  <-  m_new, l_new, O_new
//
// After the last tile, O_i is the final attention output row. Because we
// rescale O at every step, the result is mathematically equivalent to the
// naive (P V) formulation, but no full P or S is ever stored.
//
// ----------------------------------------------------------------------------
// THIS IMPLEMENTATION'S PARALLELIZATION:
//
//   Grid:  (Tr, H, B)        — one block per (Q-tile, head, batch)
//   Block: Br threads        — one thread per row inside the Q tile
//
//   Shared memory holds:
//     Qi : [Br, d]    — the Q tile this block owns (loaded once)
//     Kj : [Bc, d]    — the current K tile (reloaded each outer iteration)
//     Vj : [Bc, d]    — the current V tile (reloaded each outer iteration)
//     Sij: [Br, Bc]   — scratch for the block-score matrix
//     Oi : [Br, d]    — running output tile (kept across the j-loop)
//
// Each thread iterates over the Tc outer K/V tiles, doing its own row's
// online-softmax update. Threads cooperate only on the cooperative loads of
// Kj, Vj and on shared __syncthreads barriers; no cross-thread reductions
// are needed, which keeps the algorithm easy to read.
//
// This is the "one thread per Q row" formulation. It is the canonical
// pedagogical layout for FA-1 — clear and correct, not the fastest possible.

#include "flash_attention.h"

#include <cuda_runtime.h>
#include <math.h>
#include <math_constants.h>   // CUDART_INF_F
#include <stdio.h>

// ----------------------------------------------------------------------------
// Tile sizes.
//
// Br = rows of Q per block. Each block has Br threads, one per Q row.
// Bc = cols of K (rows of K^T) per outer iteration.
//
// 32 is a friendly choice: it equals one warp, so the Br threads form
// exactly one warp and we avoid intra-block warp coordination issues. Also
// keeps shared memory well under 48 KB for d up to 128.
// ----------------------------------------------------------------------------
static constexpr int kBr = 32;
static constexpr int kBc = 32;

// ----------------------------------------------------------------------------
// The FlashAttention-1 kernel.
//
// Layout note: Q, K, V, O are [B, H, N, d] in row-major order, so for a fixed
// (batch b, head h) the matrix starts at offset (b*H + h) * N * d.
// ----------------------------------------------------------------------------
__global__ void flash_attention_v1_kernel(
    const float* __restrict__ Q,   // [B, H, N, d]
    const float* __restrict__ K,   // [B, H, N, d]
    const float* __restrict__ V,   // [B, H, N, d]
    float*       __restrict__ O,   // [B, H, N, d]
    int N,
    int d,
    int Tc,                        // number of K/V tiles = ceil(N / Bc)
    float softmax_scale)
{
    // Each thread handles exactly one Q row in this tile.
    const int tid = threadIdx.x;            // 0 .. Br-1
    const int q_tile = blockIdx.x;          // which Q tile (0 .. Tr-1)
    const int head   = blockIdx.y;          // which head
    const int batch  = blockIdx.z;          // which batch element

    // Global row index of this thread's Q row.
    const int row = q_tile * kBr + tid;

    // Offset (in floats) of the (batch, head) slice inside Q/K/V/O.
    const int bh_offset = (batch * gridDim.y + head) * N * d;

    // ------------------------------------------------------------------
    // Carve up dynamic shared memory.
    //
    // Layout (one big block of dynamic shmem, partitioned):
    //   Qi [Br*d] | Kj [Bc*d] | Vj [Bc*d] | Oi [Br*d] | Sij [Br*Bc]
    //
    // We hold Oi in shared memory (rather than registers) because d is a
    // runtime value — a register array of dynamic length isn't allowed.
    // ------------------------------------------------------------------
    extern __shared__ float smem[];
    float* Qi  = smem;                              // [Br, d]
    float* Kj  = Qi  + kBr * d;                     // [Bc, d]
    float* Vj  = Kj  + kBc * d;                     // [Bc, d]
    float* Oi  = Vj  + kBc * d;                     // [Br, d]
    float* Sij = Oi  + kBr * d;                     // [Br, Bc]

    // ------------------------------------------------------------------
    // Load this thread's Q row into Qi[tid, :].
    //
    // Rows past N (the tail of the last tile) are zero-padded; they will
    // produce garbage internally but we'll skip the final write for them.
    // ------------------------------------------------------------------
    if (row < N) {
        const float* q_src = Q + bh_offset + row * d;
        for (int k = 0; k < d; ++k) {
            Qi[tid * d + k] = q_src[k];
        }
    } else {
        for (int k = 0; k < d; ++k) {
            Qi[tid * d + k] = 0.0f;
        }
    }

    // ------------------------------------------------------------------
    // Initialize the running online-softmax state per row.
    //   m_i = -infinity  (no max seen yet — anything will replace it)
    //   l_i = 0          (no terms summed yet)
    //   Oi  = 0          (no output accumulated yet)
    // ------------------------------------------------------------------
    float m_i = -CUDART_INF_F;
    float l_i = 0.0f;
    for (int k = 0; k < d; ++k) {
        Oi[tid * d + k] = 0.0f;
    }

    // No need to __syncthreads here yet — every thread only touches its own
    // row of Qi and Oi, and reads of Kj/Vj happen after a barrier below.

    // ==================================================================
    // OUTER LOOP — stream over K/V tiles.
    // ==================================================================
    for (int j = 0; j < Tc; ++j) {

        // --------------------------------------------------------------
        // Cooperative load of Kj and Vj from global memory into shmem.
        //
        // The K/V tile has Bc rows of d elements each = Bc*d floats. Our
        // block has Br threads, so each thread loads (Bc*d / Br) elements,
        // striding by Br. Columns beyond N (tail of last tile) get zeros;
        // we'll also mark their score as -inf below so they contribute
        // nothing to the softmax.
        // --------------------------------------------------------------
        __syncthreads();  // make sure prior iteration's Sij/Vj reads are done

        for (int idx = tid; idx < kBc * d; idx += kBr) {
            const int col_in_tile = idx / d;
            const int dim_idx     = idx - col_in_tile * d;
            const int col         = j * kBc + col_in_tile;

            if (col < N) {
                Kj[idx] = K[bh_offset + col * d + dim_idx];
                Vj[idx] = V[bh_offset + col * d + dim_idx];
            } else {
                Kj[idx] = 0.0f;
                Vj[idx] = 0.0f;
            }
        }

        __syncthreads();  // Kj, Vj now fully populated for every thread

        // --------------------------------------------------------------
        // Skip per-row work if this thread's Q row is past N. We still
        // had to participate in the cooperative load above, hence the
        // bail-out happens AFTER the second __syncthreads, not before.
        // --------------------------------------------------------------
        if (row >= N) continue;

        // --------------------------------------------------------------
        // Compute this row's block of scores: Sij[tid, :] = Qi[tid] . Kj^T,
        // scaled by softmax_scale (typically 1/sqrt(d)).
        //
        // While we're at it, track m_tilde = max over c of Sij[tid, c].
        //
        // Masked columns (col >= N) get score -inf, so exp(-inf - m) = 0
        // and they cleanly contribute nothing to softmax / output.
        // --------------------------------------------------------------
        float m_tilde = -CUDART_INF_F;

        for (int c = 0; c < kBc; ++c) {
            const int col = j * kBc + c;
            float s;
            if (col < N) {
                float dot = 0.0f;
                for (int k = 0; k < d; ++k) {
                    dot += Qi[tid * d + k] * Kj[c * d + k];
                }
                s = dot * softmax_scale;
            } else {
                s = -CUDART_INF_F;
            }
            Sij[tid * kBc + c] = s;
            if (s > m_tilde) m_tilde = s;
        }

        // --------------------------------------------------------------
        // Edge case: if every column in this K/V tile is masked, m_tilde
        // remains -inf and exp(-inf - (-inf)) = exp(NaN) = NaN. That can
        // only happen if the whole tile lies past N, in which case there
        // is genuinely nothing to add — skip the update entirely.
        // --------------------------------------------------------------
        if (m_tilde == -CUDART_INF_F) continue;

        // --------------------------------------------------------------
        // Convert scores to (unnormalized) probabilities and sum them:
        //   p_tilde[c] = exp(Sij[c] - m_tilde)
        //   l_tilde    = sum_c p_tilde[c]
        //
        // We overwrite Sij in place with p_tilde to save shared memory.
        // --------------------------------------------------------------
        float l_tilde = 0.0f;
        for (int c = 0; c < kBc; ++c) {
            const float p = expf(Sij[tid * kBc + c] - m_tilde);
            Sij[tid * kBc + c] = p;
            l_tilde += p;
        }

        // --------------------------------------------------------------
        // Online-softmax merge of the running state (m_i, l_i, Oi) with
        // this tile's block state (m_tilde, l_tilde, p_tilde @ Vj).
        //
        //   m_new = max(m_i, m_tilde)
        //   alpha = exp(m_i     - m_new)   downscale factor for old terms
        //   beta  = exp(m_tilde - m_new)   downscale factor for new terms
        //   l_new = alpha * l_i + beta * l_tilde
        //
        //   O_new = (1/l_new) * (l_i * alpha * O_i  +  beta * (P_tilde @ Vj))
        //
        // Why this is correct: the unnormalized exponentials in the old
        // partial sum used scale exp(-m_i), and the new tile's used
        // exp(-m_tilde). To combine them under the common scale exp(-m_new)
        // we multiply by alpha and beta respectively. l is the matching
        // denominator. Dividing once by l_new normalizes everything to a
        // proper softmax with respect to all columns seen so far.
        // --------------------------------------------------------------
        const float m_new = fmaxf(m_i, m_tilde);
        const float alpha = expf(m_i     - m_new);
        const float beta  = expf(m_tilde - m_new);
        const float l_new = alpha * l_i + beta * l_tilde;
        const float inv_l_new = 1.0f / l_new;

        // For each output column k:
        //   pv = sum_c p_tilde[c] * Vj[c, k]
        //   Oi[k] = (l_i * alpha * Oi[k] + beta * pv) / l_new
        for (int k = 0; k < d; ++k) {
            float pv = 0.0f;
            for (int c = 0; c < kBc; ++c) {
                pv += Sij[tid * kBc + c] * Vj[c * d + k];
            }
            const float old_contrib = l_i * alpha * Oi[tid * d + k];
            const float new_contrib = beta * pv;
            Oi[tid * d + k] = (old_contrib + new_contrib) * inv_l_new;
        }

        // Commit the running state for the next outer iteration.
        m_i = m_new;
        l_i = l_new;
    }

    // ==================================================================
    // Write the final O row out to global memory.
    // ==================================================================
    if (row < N) {
        float* o_dst = O + bh_offset + row * d;
        for (int k = 0; k < d; ++k) {
            o_dst[k] = Oi[tid * d + k];
        }
    }
}

// ----------------------------------------------------------------------------
// Host launcher.
// ----------------------------------------------------------------------------
cudaError_t flash_attention_v1_forward(
    const float* d_Q,
    const float* d_K,
    const float* d_V,
    float*       d_O,
    int B, int H, int N, int d,
    float softmax_scale,
    cudaStream_t stream)
{
    if (B <= 0 || H <= 0 || N <= 0 || d <= 0) {
        return cudaErrorInvalidValue;
    }

    // Number of Q tiles (Tr) and K/V tiles (Tc), rounded up.
    const int Tr = (N + kBr - 1) / kBr;
    const int Tc = (N + kBc - 1) / kBc;

    // Dynamic shared memory:  Qi + Kj + Vj + Oi (each [tile, d])  +  Sij [Br, Bc]
    const size_t smem_bytes =
        (kBr * d + kBc * d + kBc * d + kBr * d + kBr * kBc) * sizeof(float);

    // Per-block shared memory has a default cap of 48 KB on almost every GPU,
    // but Ampere (sm_80/86) and newer architectures expose an "opt-in" larger
    // cap (~100 KB on sm_86). For larger head_dim we need to raise the limit
    // explicitly. We query the device and opt in up to the device maximum.
    //
    // Note: cudaFuncSetAttribute is per-kernel and persists across launches,
    // so it's safe — and cheap — to call before every launch.
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return cudaGetLastError();

    int max_optin_smem = 48 * 1024;
    cudaDeviceGetAttribute(&max_optin_smem,
                           cudaDevAttrMaxSharedMemoryPerBlockOptin, device);

    if (smem_bytes > static_cast<size_t>(max_optin_smem)) {
        fprintf(stderr,
                "[flash_attention] head_dim=%d requires %zu B shmem, exceeds "
                "the device's opt-in max of %d B. Reduce d (or the tile size "
                "Br/Bc in flash_attention.cu).\n",
                d, smem_bytes, max_optin_smem);
        return cudaErrorInvalidConfiguration;
    }

    if (smem_bytes > 48 * 1024) {
        cudaError_t e = cudaFuncSetAttribute(
            flash_attention_v1_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes));
        if (e != cudaSuccess) return e;
    }

    dim3 grid(Tr, H, B);
    dim3 block(kBr);

    flash_attention_v1_kernel<<<grid, block, smem_bytes, stream>>>(
        d_Q, d_K, d_V, d_O, N, d, Tc, softmax_scale);

    return cudaGetLastError();
}
