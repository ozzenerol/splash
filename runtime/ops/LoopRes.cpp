#include "ops/LoopRes.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {
constexpr uint32_t kThreads = 256;
} // namespace

uint64_t LoopResScratch::bytesFor(const LoopResConfig &config, uint32_t hidden, uint32_t rows) noexcept {
  if (!config.enabled() || !rows) return 0;
  const uint64_t bankElems = uint64_t{config.bankSlots()} * rows * hidden;
  const uint64_t bankVBytes = bankElems * sizeof(uint16_t);
  const uint64_t bankKnBytes = bankElems * sizeof(float);
  const uint64_t hcNormBytes = config.queryRank ? uint64_t{rows} * hidden * sizeof(float) : 0;
  const uint64_t qMidBytes = config.queryRank ? uint64_t{rows} * config.queryRank * sizeof(float) : 0;
  const uint64_t qOutBytes = uint64_t{rows} * hidden * sizeof(float);
  return bankVBytes + bankKnBytes + hcNormBytes + qMidBytes + qOutBytes;
}

LoopResScratch LoopResScratch::allocate(metal::MetalBackend &backend, const LoopResConfig &config, uint32_t hidden,
                                        uint32_t rows) {
  LoopResScratch s;
  if (!config.enabled() || !rows) return s;
  s.strideRows = rows;
  const uint64_t bankElems = uint64_t{config.bankSlots()} * rows * hidden;
  s.bankV = backend.allocateBuffer(bankElems * sizeof(uint16_t), metal::BufferStorage::Private, "loopres-bank-v");
  s.bankKn = backend.allocateBuffer(bankElems * sizeof(float), metal::BufferStorage::Private, "loopres-bank-kn");
  if (config.queryRank) {
    s.hcNorm = backend.allocateBuffer(uint64_t{rows} * hidden * sizeof(float), metal::BufferStorage::Private,
                                      "loopres-hc-norm");
    s.qMid = backend.allocateBuffer(uint64_t{rows} * config.queryRank * sizeof(float), metal::BufferStorage::Private,
                                    "loopres-q-mid");
  }
  s.qOut =
      backend.allocateBuffer(uint64_t{rows} * hidden * sizeof(float), metal::BufferStorage::Private, "loopres-q-out");
  return s;
}

std::vector<metal::MetalBuffer> LoopResScratch::buffers() const {
  std::vector<metal::MetalBuffer> list;
  for (const auto &buf : {bankV, bankKn, hcNorm, qMid, qOut}) {
    if (buf) list.push_back(buf);
  }
  return list;
}

void LoopRes::addStoreBank(metal::CommandGraph &graph, metal::MetalBuffer input, const LoopResWeights &weights,
                           const LoopResScratch &scratch, uint32_t hidden, uint32_t rows, uint32_t slot) {
  if (!rows) return;
  const LoopResStoreParams p{rows, hidden, slot, scratch.strideRows};
  graph.add("loopres_store_bank", {std::move(input), weights.normKey, scratch.bankV, scratch.bankKn}, p, {rows, 1, 1},
            {kThreads, 1, 1});
}

void LoopRes::addRoute(metal::CommandGraph &graph, const LoopResConfig &config, const LoopResWeights &weights,
                       const LoopResScratch &scratch, metal::MetalBuffer output, uint32_t hidden, uint32_t rows,
                       uint32_t passIdx, uint32_t siteIdx) {
  if (!rows) return;
  const uint32_t S = config.superblocks();
  const uint32_t numPassSlots = config.passSlots();
  const uint32_t numKeyIds = config.keyIds();
  const uint32_t numRelSlots = config.keyIds();
  const uint32_t pIdx = std::min<uint32_t>(passIdx - 2, numPassSlots - 1);
  const uint32_t numSites = config.sites();

  LoopResRouteParams rp{};
  rp.rows = rows;
  rp.hidden = hidden;
  rp.numHeads = config.numHeads;
  rp.headDim = hidden / config.numHeads;
  rp.siteIdx = siteIdx;
  rp.numRelSlots = numRelSlots;
  rp.bankStrideRows = scratch.strideRows;

  auto addSrc = [&](uint32_t slot, uint32_t kid, uint32_t rid) {
    if (rp.numSources >= SPLASH_LOOPRES_MAX_SOURCES) {
      throw std::logic_error("LoopRes router exceeded maximum source count");
    }
    const uint32_t idx = rp.numSources++;
    rp.srcSlots[idx] = slot;
    rp.keyIds[idx] = std::min<uint32_t>(kid, numKeyIds - 1);
    rp.relIds[idx] = std::min<uint32_t>(rid, numRelSlots - 1);
  };

  // 1. Prelude anchor h_pre
  if (config.includePrelude) addSrc(0, 0, 0);

  // 2. Windowed previous completed loops r' in [max(1, r-W) .. r-1]
  const uint32_t rStart =
      config.window == 0 ? 1 : (passIdx > config.window ? passIdx - config.window : 1);
  for (uint32_t rPrev = rStart; rPrev < passIdx; ++rPrev) {
    const uint32_t lag = passIdx - rPrev;
    if (!config.granularityLoop) {
      for (uint32_t sPrev = 0; sPrev < S; ++sPrev) {
        addSrc(1 + (rPrev - 1) * S + sPrev, 1 + (rPrev - 1) * S + sPrev, 1 + lag * S + sPrev);
      }
    } else {
      const uint32_t sPrev = S - 1;
      addSrc(1 + (rPrev - 1) * S + sPrev, 1 + (rPrev - 1) * S + sPrev, 1 + lag * S + sPrev);
    }
  }

  // 3. Completed super-blocks of current loop r
  if (siteIdx > 0) {
    if (!config.granularityLoop) {
      const uint32_t sUpper = siteIdx >= S ? S : siteIdx;
      for (uint32_t sCur = 0; sCur < sUpper; ++sCur) {
        addSrc(1 + (passIdx - 1) * S + sCur, 1 + (passIdx - 1) * S + sCur, 1 + sCur);
      }
    } else {
      const uint32_t sCur = S - 1;
      addSrc(1 + (passIdx - 1) * S + sCur, 1 + (passIdx - 1) * S + sCur, 1 + sCur);
    }
  }

  if (!rp.numSources) throw std::logic_error("LoopRes router empty source set");

  const LoopResQueryParams qp{rows, hidden, config.queryRank, siteIdx, pIdx, numSites, 0, 0};
  if (config.queryRank > 0) {
    const uint32_t hCurrSlot = rp.srcSlots[rp.numSources - 1];
    const LoopResNormParams np{rows, hidden, hCurrSlot, scratch.strideRows};
    graph.add("loopres_rms_norm", {scratch.bankV, weights.normQuery, scratch.hcNorm}, np, {rows, 1, 1},
              {kThreads, 1, 1});
    graph.add("loopres_query_proj1", {scratch.hcNorm, weights.aQ, scratch.qMid}, qp, {config.queryRank, rows, 1},
              {kThreads, 1, 1});
    graph.add("loopres_query_proj2", {scratch.qMid, weights.bQ, weights.wPseudo, scratch.qOut}, qp, {rows, 1, 1},
              {kThreads, 1, 1});
  } else {
    graph.add("loopres_broadcast_pseudo", {weights.wPseudo, scratch.qOut}, qp, {rows, 1, 1}, {kThreads, 1, 1});
  }

  graph.add("loopres_route",
            {scratch.bankV, scratch.bankKn, weights.kLoop, weights.relBias, scratch.qOut, std::move(output)}, rp,
            {config.numHeads, rows, 1}, {kThreads, 1, 1});
}

} // namespace splash::ops
