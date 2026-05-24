// flash_attention.h
//
// Public interface to the FlashAttention-1 forward pass.
//
// FlashAttention is an IO-aware attention algorithm: instead of materializing
// the full N x N attention score matrix S = Q K^T in HBM (slow + huge), it
// streams Q, K, V through fast on-chip SRAM (shared memory) in tiles and uses
// the "online softmax" trick to fold each tile's contribution into the running
// output O without ever writing S back to global memory.
//
// Shapes (row-major, contiguous):
//   Q, K, V, O : [B, H, N, d]
// where
//   B = batch size, H = number of attention heads, N = sequence length,
//   d = per-head dimension.
//
// All tensors are float32 and live in device (GPU) memory.
//
// The launcher picks a tile size (Br for Q rows, Bc for K/V rows) and launches
// one thread block per (batch, head, Q-tile). Each block holds Br threads —
// i.e. one thread per row of the Q tile it owns.

#pragma once

#include <cuda_runtime.h>

// Launch FlashAttention-1 forward.
//
// Inputs (device pointers):
//   d_Q, d_K, d_V : [B, H, N, d] float32
// Output (device pointer):
//   d_O : [B, H, N, d] float32, will be overwritten.
//
// softmax_scale is the multiplier applied to QK^T before softmax; the standard
// choice is 1 / sqrt(d).
//
// Returns the cudaError_t of the kernel launch (cudaSuccess on success).
cudaError_t flash_attention_v1_forward(
    const float* d_Q,
    const float* d_K,
    const float* d_V,
    float*       d_O,
    int B, int H, int N, int d,
    float softmax_scale,
    cudaStream_t stream = 0);
