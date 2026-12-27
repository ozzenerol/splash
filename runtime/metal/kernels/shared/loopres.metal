#include "metal/abi/KernelABI.h"
#include "metal/abi/LoopRes.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>

using namespace metal;

// LoopRes recurrent-depth router kernels (Sabi-Noema-1.5, R >= 2).
// All router math runs in FP32 matching llama.cpp's loopres patch, with bankV
// stored in bfloat (matching the residual stream) and bankKn stored in float.

kernel void loopres_store_bank(
    device const bfloat *input [[buffer(0)]],
    device const float *normKey [[buffer(1)]],
    device bfloat *bankV [[buffer(2)]],
    device float *bankKn [[buffer(3)]],
    constant LoopResStoreParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float reductions[8];
  if (row >= p.rows) return;
  const ulong inBase = ulong(row) * p.hidden;
  const ulong bankBase = (ulong(p.slot) * p.bankStrideRows + row) * p.hidden;
  const float inv = rms_inverse(input + inBase, p.hidden, reductions, tid, lane, sg);
  for (uint c = tid; c < p.hidden; c += 256) {
    const bfloat raw = input[inBase + c];
    bankV[bankBase + c] = raw;
    bankKn[bankBase + c] = float(raw) * inv * normKey[c];
  }
}

kernel void loopres_rms_norm(
    device const bfloat *bankV [[buffer(0)]],
    device const float *normQuery [[buffer(1)]],
    device float *hcNorm [[buffer(2)]],
    constant LoopResNormParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float reductions[8];
  if (row >= p.rows) return;
  const ulong srcBase = (ulong(p.srcSlot) * p.bankStrideRows + row) * p.hidden;
  const ulong outBase = ulong(row) * p.hidden;
  const float inv = rms_inverse(bankV + srcBase, p.hidden, reductions, tid, lane, sg);
  for (uint c = tid; c < p.hidden; c += 256) {
    hcNorm[outBase + c] = float(bankV[srcBase + c]) * inv * normQuery[c];
  }
}

// q_mid[row, r] = silu(dot(hcNorm[row, :], a_q[site, r, :]))
// Grid: (queryRank, rows), threadgroup: 256.
kernel void loopres_query_proj1(
    device const float *hcNorm [[buffer(0)]],
    device const float *aQ [[buffer(1)]],
    device float *qMid [[buffer(2)]],
    constant LoopResQueryParams &p [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float reductions[8];
  const uint r = gid.x;
  const uint row = gid.y;
  if (r >= p.queryRank || row >= p.rows) return;
  const ulong inBase = ulong(row) * p.hidden;
  const ulong wBase = (ulong(p.siteIdx) * p.queryRank + r) * p.hidden;
  float sum = 0.0f;
  for (uint c = tid; c < p.hidden; c += 256) {
    sum += hcNorm[inBase + c] * aQ[wBase + c];
  }
  sum = simd_sum(sum);
  if (lane == 0) reductions[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float total = 0.0f;
    for (uint i = 0; i < 8; ++i) total += reductions[i];
    qMid[ulong(row) * p.queryRank + r] = total / (1.0f + exp(-total));
  }
}

// qOut[row, c] = dot(qMid[row, :], b_q[site, c, :]) + w_pseudo[passSlot, site, c]
// Grid: rows, threadgroup: 256.
kernel void loopres_query_proj2(
    device const float *qMid [[buffer(0)]],
    device const float *bQ [[buffer(1)]],
    device const float *wPseudo [[buffer(2)]],
    device float *qOut [[buffer(3)]],
    constant LoopResQueryParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (row >= p.rows) return;
  const ulong midBase = ulong(row) * p.queryRank;
  const ulong bSiteBase = ulong(p.siteIdx) * p.hidden * p.queryRank;
  const ulong psBase = (ulong(p.passSlot) * p.numSites + p.siteIdx) * p.hidden;
  const ulong outBase = ulong(row) * p.hidden;
  for (uint c = tid; c < p.hidden; c += 256) {
    const ulong wBase = bSiteBase + ulong(c) * p.queryRank;
    float sum = wPseudo[psBase + c];
    for (uint r = 0; r < p.queryRank; ++r) {
      sum += qMid[midBase + r] * bQ[wBase + r];
    }
    qOut[outBase + c] = sum;
  }
}

// When queryRank == 0: qOut[row, c] = w_pseudo[passSlot, site, c]
kernel void loopres_broadcast_pseudo(
    device const float *wPseudo [[buffer(0)]],
    device float *qOut [[buffer(1)]],
    constant LoopResQueryParams &p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (row >= p.rows) return;
  const ulong psBase = (ulong(p.passSlot) * p.numSites + p.siteIdx) * p.hidden;
  const ulong outBase = ulong(row) * p.hidden;
  for (uint c = tid; c < p.hidden; c += 256) {
    qOut[outBase + c] = wPseudo[psBase + c];
  }
}

// Multi-head attention over the K bank slots for (row, head).
// Grid: (numHeads, rows), threadgroup: 256.
kernel void loopres_route(
    device const bfloat *bankV [[buffer(0)]],
    device const float *bankKn [[buffer(1)]],
    device const float *kLoop [[buffer(2)]],
    device const float *relBias [[buffer(3)]],
    device const float *qOut [[buffer(4)]],
    device bfloat *output [[buffer(5)]],
    constant LoopResRouteParams &p [[buffer(6)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float reductions[8];
  threadgroup float weights[SPLASH_LOOPRES_MAX_SOURCES];
  const uint h = gid.x;
  const uint row = gid.y;
  if (h >= p.numHeads || row >= p.rows) return;

  const uint headOffset = h * p.headDim;
  const ulong qBase = ulong(row) * p.hidden + headOffset;
  const ulong biasBase = (ulong(p.siteIdx) * p.numHeads + h) * p.numRelSlots;
  const float scale = rsqrt(float(p.headDim));

  for (uint j = 0; j < p.numSources; ++j) {
    const ulong knBase = (ulong(p.srcSlots[j]) * p.bankStrideRows + row) * p.hidden + headOffset;
    const ulong klBase = ulong(p.keyIds[j]) * p.hidden + headOffset;
    float dot = 0.0f;
    for (uint c = tid; c < p.headDim; c += 256) {
      dot += (bankKn[knBase + c] + kLoop[klBase + c]) * qOut[qBase + c];
    }
    dot = simd_sum(dot);
    if (lane == 0) reductions[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float total = 0.0f;
      for (uint i = 0; i < 8; ++i) total += reductions[i];
      weights[j] = total * scale + relBias[biasBase + p.relIds[j]];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0) {
    float maxLogit = weights[0];
    for (uint j = 1; j < p.numSources; ++j) maxLogit = max(maxLogit, weights[j]);
    float sumExp = 0.0f;
    for (uint j = 0; j < p.numSources; ++j) {
      weights[j] = exp(weights[j] - maxLogit);
      sumExp += weights[j];
    }
    const float invSum = 1.0f / sumExp;
    for (uint j = 0; j < p.numSources; ++j) weights[j] *= invSum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong outBase = ulong(row) * p.hidden + headOffset;
  for (uint c = tid; c < p.headDim; c += 256) {
    float acc = 0.0f;
    for (uint j = 0; j < p.numSources; ++j) {
      const ulong vBase = (ulong(p.srcSlots[j]) * p.bankStrideRows + row) * p.hidden + headOffset;
      acc += weights[j] * float(bankV[vBase + c]);
    }
    output[outBase + c] = bfloat(acc);
  }
}
