#pragma once

#include "LayerLoop.hpp"
#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "metal/abi/RoPE.h"
#include "ops/Linear.hpp"
#include "ops/LoopRes.hpp"
#include "ops/Normalization.hpp"
#include "ops/Vision.hpp"

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace splash::model {

struct GgufTargetPlan;
struct SafetensorsTargetPlan;

struct Qwen3_8Layout final : QwenHybridLayout {
  static constexpr std::string_view modelType = "qwen3_5_text";
  static constexpr std::string_view ggufArchitecture = "qwen35";

  // Optional LoopRes recurrent-depth routing (Sabi-Noema-1.5).
  ops::LoopResConfig loopres{};

  constexpr Qwen3_8Layout()
      : QwenHybridLayout{{.nativeContextTokens = 262'144,
                          .yarnContextTokens = 1'010'000,
                          .layers = 64,
                          .hiddenSize = 5120,
                          .vocabularySize = 248320,
                          .packedGdnWidth = 16640,
                          .packedFullWidth = 14336,
                          .convolutionDimension = 10240,
                          .gdnKeyHeads = 16,
                          .gdnValueHeads = 48,
                          .gdnHeadDimension = 128,
                          .attentionWidth = 6144,
                          .attentionQueryHeads = 24,
                          .attentionKvHeads = 4,
                          .attentionHeadDimension = 256,
                          .attentionNormMean = 1.491F,
                          .rotaryPairs = SPLASH_TARGET_ROPE_PAIRS,
                          .rotaryTheta = 10'000'000.0F,
                          .fullAttentionPeriod = 4,
                          .maskToken = 248070,
                          .stopTokens = {248044, 248046},
                          .draftVocabulary = kQwenDraftVocabulary,
                          .narrowDraftVocabulary = kQwenNarrowDraftVocabulary,
                          .ffnKind = QwenFfnKind::Dense,
                          .intermediateSize = 17408},
                         "Qwen3.8-27B"} {}
  bool operator==(const Qwen3_8Layout &) const = default;

  [[nodiscard]] constexpr bool looped() const noexcept { return loopres.enabled(); }
  // The layers its weights hold: the loop's later passes reuse the first pass's.
  [[nodiscard]] constexpr uint32_t weightLayers() const noexcept {
    return looped() ? layers - (loopres.numLoops - 1) * (loopres.loopEnd - loopres.loopStart) : layers;
  }
  [[nodiscard]] constexpr LayerLoop loop() const noexcept {
    return looped() ? LayerLoop{weightLayers(), loopres.loopStart, loopres.loopEnd, loopres.numLoops}
                    : LayerLoop{layers, 0, 0, 1};
  }
  [[nodiscard]] constexpr Qwen3_8Layout withLoopRes(ops::LoopResConfig cfg) const noexcept {
    Qwen3_8Layout out = *this;
    if (cfg.enabled()) {
      out.loopres = cfg;
      out.layers = layers + (cfg.numLoops - 1) * (cfg.loopEnd - cfg.loopStart);
    }
    return out;
  }
  // The layout its images and weights are planned with: no loop, so its layer count is physical.
  [[nodiscard]] constexpr Qwen3_8Layout weightLayout() const noexcept {
    Qwen3_8Layout base = *this;
    base.layers = weightLayers();
    base.loopres = {};
    return base;
  }
};

struct Qwen3_8LayerWeights final {
  ops::NormWeights inputNorm;
  QwenMixerWeights mixer;
  ops::NormWeights postAttentionNorm;
  QwenDenseFfnWeights ffn;
};

// `loopres` holds the router's tensors; its layout keeps the looped layer count.
struct Qwen3_8Weights final : QwenTargetWeightsBase {
  Qwen3_8Layout layout;
  std::vector<Qwen3_8LayerWeights> layers;
  ops::NormWeights finalNorm;
  std::optional<ops::LoopResWeights> loopres;
};

// From a GGUF's or a checkpoint's images: one per weight layer, then the head's, the embedding's and,
// where the layout loops, the LoopRes router's. The weights keep the looped layout.
[[nodiscard]] Qwen3_8Weights loadTargetWeights(metal::MetalBackend &backend, Qwen3_8Layout layout,
                                               const QwenTargetFiles &files);

[[nodiscard]] GgufTargetPlan ggufTargetPlan(const Qwen3_8Layout &layout);
// Lays out the same images as the GGUF's plan.
[[nodiscard]] SafetensorsTargetPlan safetensorsTargetPlan(const Qwen3_8Layout &layout);

[[nodiscard]] std::unique_ptr<QwenTarget> makeQwenTarget(const Qwen3_8Weights &weights,
                                                         const QwenTargetGeometry &geometry,
                                                         metal::MetalBackend &backend,
                                                         const ops::ExecutionPlans &operators,
                                                         uint32_t prefillChunks);
[[nodiscard]] QwenTargetScratchBytes qwenTargetScratchBytes(const Qwen3_8Layout &layout,
                                                            const QwenTargetGeometry &geometry,
                                                            uint32_t prefillChunks, uint64_t tableRowBytes);

} // namespace splash::model
