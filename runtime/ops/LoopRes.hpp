#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/LoopRes.h"

#include <cstdint>
#include <vector>

namespace splash::ops {

struct LoopResConfig final {
  uint32_t numLoops = 1;
  uint32_t maxLoops = 1;
  uint32_t loopStart = 0;
  uint32_t loopEnd = 0;
  uint32_t window = 0;
  uint32_t queryRank = 0;
  uint32_t numHeads = 1;
  bool includePrelude = true;
  bool exitAttn = true;
  bool granularityLoop = false;

  bool operator==(const LoopResConfig &) const = default;

  [[nodiscard]] constexpr bool enabled() const noexcept {
    return numLoops >= 2 && loopEnd > loopStart;
  }
  [[nodiscard]] constexpr uint32_t superblocks() const noexcept {
    return enabled() ? (loopEnd - loopStart) / 4 : 0;
  }
  [[nodiscard]] constexpr uint32_t sites() const noexcept {
    return superblocks() + (exitAttn ? 1u : 0u);
  }
  [[nodiscard]] constexpr uint32_t passSlots() const noexcept {
    return maxLoops > 1 ? maxLoops - 1 : 1;
  }
  [[nodiscard]] constexpr uint32_t keyIds() const noexcept {
    return 1 + maxLoops * superblocks();
  }
  [[nodiscard]] constexpr uint32_t bankSlots() const noexcept {
    return 1 + numLoops * superblocks();
  }
};

struct LoopResWeights final {
  metal::MetalBuffer normKey;
  metal::MetalBuffer kLoop;
  metal::MetalBuffer wPseudo;
  metal::MetalBuffer relBias;
  metal::MetalBuffer normQuery;
  metal::MetalBuffer aQ;
  metal::MetalBuffer bQ;
};

struct LoopResScratch final {
  metal::MetalBuffer bankV;
  metal::MetalBuffer bankKn;
  metal::MetalBuffer hcNorm;
  metal::MetalBuffer qMid;
  metal::MetalBuffer qOut;
  uint32_t strideRows = 0;

  [[nodiscard]] static uint64_t bytesFor(const LoopResConfig &config, uint32_t hidden, uint32_t rows) noexcept;
  [[nodiscard]] static LoopResScratch allocate(metal::MetalBackend &backend, const LoopResConfig &config,
                                               uint32_t hidden, uint32_t rows);
  [[nodiscard]] std::vector<metal::MetalBuffer> buffers() const;
};

struct LoopRes final {
  static void addStoreBank(metal::CommandGraph &graph, metal::MetalBuffer input, const LoopResWeights &weights,
                           const LoopResScratch &scratch, uint32_t hidden, uint32_t rows, uint32_t slot);

  // passIdx is 1-indexed (2..R), siteIdx is 0..S (S = exit site).
  static void addRoute(metal::CommandGraph &graph, const LoopResConfig &config, const LoopResWeights &weights,
                       const LoopResScratch &scratch, metal::MetalBuffer output, uint32_t hidden, uint32_t rows,
                       uint32_t passIdx, uint32_t siteIdx);
};

} // namespace splash::ops
