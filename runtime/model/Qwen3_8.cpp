#include "model/Qwen3_8.hpp"
#include "model/QwenTargetLoader.hpp"

#include <cstring>
#include <map>

namespace splash::model {
namespace {

// Attaches a Prism ML GGUF's input rotation, which gguf::planImages checked: block projections multiply H (D x), the
// token table gathers D (H r), and the GDN writes its value heads grouped.
void rotateInputs(metal::MetalBackend &backend, Qwen3_8Weights &weights, const GgufRotation &rotation) {
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  std::map<uint32_t, metal::MetalBuffer> signs;
  for (const auto &[width, values] : rotation.signs) {
    metal::MetalBuffer buffer = backend.allocateBuffer(width, metal::BufferStorage::Shared, "rotation-signs");
    std::memcpy(buffer.contents(), values.data(), width);
    signs.emplace(width, std::move(buffer));
  }
  const auto signsOf = [&](uint32_t width) {
    const auto found = signs.find(width);
    if (found == signs.end()) throw WeightStoreError("the rotation has no signs of width " + std::to_string(width));
    return found->second;
  };
  const auto rotate = [&](ops::Projection &projection) { projection.rotation.signs = signsOf(projection.inputSize); };
  for (auto &layer : weights.layers) {
    std::visit([&](auto &mixer) {
      rotate(mixer.inputProjection);
      rotate(mixer.outputProjection);
    }, layer.mixer);
    if (auto *gdn = std::get_if<QwenGdnWeights>(&layer.mixer)) gdn->outputHeadOrder = ops::GdnHeadOrder::Grouped;
    rotate(layer.ffn.gate);
    rotate(layer.ffn.up);
    rotate(layer.ffn.down);
  }
  rotate(weights.logitsProjection);
  weights.tokenEmbedding.rotation.signs = signsOf(weights.tokenEmbedding.inputSize);
  weights.actualAllocatedBytes += metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
}

// The table image's LoopRes tensors, in the order gguf::planImages laid them out.
ops::LoopResWeights readLoopResWeights(WeightFile &file, const Qwen3_8Layout &layout) {
  const ops::LoopResConfig &cfg = layout.loopres;
  const uint64_t hidden = layout.hiddenSize;
  ops::LoopResWeights w;
  w.normKey = file.section(hidden * kFloat32Bytes, "loopres-norm-key");
  w.kLoop = file.section(cfg.keyIds() * hidden * kFloat32Bytes, "loopres-k-loop");
  w.wPseudo = file.section(cfg.passSlots() * cfg.sites() * hidden * kFloat32Bytes, "loopres-w-pseudo");
  w.relBias = file.section(cfg.sites() * cfg.numHeads * cfg.keyIds() * kFloat32Bytes, "loopres-rel-bias");
  if (cfg.queryRank > 0) {
    w.normQuery = file.section(hidden * kFloat32Bytes, "loopres-norm-query");
    w.aQ = file.section(cfg.sites() * cfg.queryRank * hidden * kFloat32Bytes, "loopres-a-q");
    w.bQ = file.section(cfg.sites() * hidden * cfg.queryRank * kFloat32Bytes, "loopres-b-q");
  }
  return w;
}

} // namespace

GgufTargetPlan ggufTargetPlan(const Qwen3_8Layout &layout) {
  return ggufTargetPlan<Qwen3_8Layout>(layout.weightLayout());
}

SafetensorsTargetPlan safetensorsTargetPlan(const Qwen3_8Layout &layout) {
  return safetensorsTargetPlan<Qwen3_8Layout>(layout.weightLayout());
}

QwenTargetScratchBytes qwenTargetScratchBytes(const Qwen3_8Layout &layout, const QwenTargetGeometry &geometry,
                                              uint32_t prefillChunks, uint64_t) {
  if (!layout.looped()) return {};
  return {
      .prefill = uint64_t{prefillChunks} *
                 ops::LoopResScratch::bytesFor(layout.loopres, geometry.hiddenSize,
                                               ExecutionLimits::prefillTokenBudget),
      .decode = ops::LoopResScratch::bytesFor(layout.loopres, geometry.hiddenSize, geometry.stepStorageRows()),
  };
}

Qwen3_8Weights loadTargetWeights(metal::MetalBackend &backend, Qwen3_8Layout layout, const QwenTargetFiles &files) {
  // The images load as those of a layout without a loop; the weights keep the looped layout.
  const Qwen3_8Layout weightLayout = layout.weightLayout();
  Qwen3_8Weights weights = loadQwenTarget<Qwen3_8Weights>(
      backend, weightLayout, files, [&](auto &loader, const BlockTargetFormat &format, const MoeExperts &) {
        Qwen3_8Weights result = readQwenTargetWeights<Qwen3_8Weights>(
            weightLayout, loader, format,
            [&](WeightFile &file, Qwen3_8LayerWeights &layer, uint32_t) {
              layer.ffn = readDenseFfn(file, format, weightLayout);
            });
        result.layout = layout;
        if (layout.looped()) {
          WeightFile table = loader.table();
          result.loopres = readLoopResWeights(table, layout);
          result.files.push_back(table.finish());
        }
        return result;
      });
  if (const auto *gguf = std::get_if<std::reference_wrapper<GgufTargetLoader>>(&files))
    if (const std::optional<GgufRotation> &rotation = gguf->get().rotation()) rotateInputs(backend, weights, *rotation);
  return weights;
}

} // namespace splash::model
