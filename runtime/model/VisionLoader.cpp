#include "model/VisionLoader.hpp"
#include "metal/abi/Vision.h"
#include "model/Exl3Codec.hpp"
#include "model/GgufFile.hpp"
#include "model/InklingVision.hpp"
#include "model/QwenVision.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/VisionPreparation.hpp"
#include "model/WeightLayout.hpp"

#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <string_view>
#include <cerrno>
#include <cmath>
#include <functional>
#include <memory>
#include <set>
#include <span>
#include <system_error>

namespace splash::model {
namespace {

using vision::Exl3Tensor;
using vision::Plan;
using vision::Section;

// The sections of a Qwen tower's layout, in file order, placed after the
// header block.
Plan qwenPlan(const ops::VisionLayout &l) {
  Plan result{l.depth, l.patchSize, 0, {}};
  auto &sections = result.sections;
  const auto add = [&](std::string mlx, std::string gguf, uint32_t rows, uint32_t columns = 1,
                       uint32_t paddedRows = 0, uint32_t paddedColumns = 0) {
    sections.push_back({"vision_tower." + mlx, std::move(gguf), rows, columns, paddedRows ? paddedRows : rows,
                        paddedColumns ? paddedColumns : columns});
  };
  const auto affine = [&](const std::string &mlx, const std::string &gguf, uint32_t rows, uint32_t columns,
                          uint32_t paddedRows = 0, uint32_t paddedColumns = 0) {
    add(mlx + ".weight", gguf + ".weight", rows, columns, paddedRows, paddedColumns);
    add(mlx + ".bias", gguf + ".bias", rows, 1, paddedRows);
  };
  const auto norm = [&](const std::string &mlx, const std::string &gguf) {
    add(mlx + ".weight", gguf + ".weight", l.hiddenSize);
    add(mlx + ".bias", gguf + ".bias", l.hiddenSize);
  };
  affine("patch_embed.proj", "v.patch_embd", l.hiddenSize, l.patchDimension);
  sections.front().patch = true;
  add("pos_embed.weight", "v.position_embd.weight", l.positionGridSide * l.positionGridSide, l.hiddenSize);
  for (uint32_t i = 0; i < l.depth; ++i) {
    const auto mlx = "blocks." + std::to_string(i) + ".", gguf = "v.blk." + std::to_string(i) + ".";
    norm(mlx + "norm1", gguf + "ln1");
    affine(mlx + "attn.qkv", gguf + "attn_qkv", 3 * l.hiddenSize, l.hiddenSize);
    affine(mlx + "attn.proj", gguf + "attn_out", l.hiddenSize, l.hiddenSize);
    norm(mlx + "norm2", gguf + "ln2");
    affine(mlx + "mlp.linear_fc1", gguf + "ffn_up", l.intermediateSize, l.hiddenSize, l.paddedIntermediateSize);
    affine(mlx + "mlp.linear_fc2", gguf + "ffn_down", l.hiddenSize, l.intermediateSize, 0, l.paddedIntermediateSize);
  }
  norm("merger.norm", "v.post_ln");
  affine("merger.linear_fc1", "mm.0", l.mergedHiddenSize, l.mergedHiddenSize);
  affine("merger.linear_fc2", "mm.2", l.outputHiddenSize, l.mergedHiddenSize);
  uint64_t at = kWeightFileAlignment;
  for (auto &s : sections) {
    s.offset = at;
    at = alignWeightOffset(at + uint64_t(s.storedRows) * s.storedColumns * kBFloat16Bytes);
  }
  result.bytes = at;
  return result;
}

// A source tensor of a dtype preparation reads.
vision::Input input(std::string name, SourceTensor tensor) {
  if (tensor.dtype != "BF16" && tensor.dtype != "F16" && tensor.dtype != "F32")
    throw WeightStoreError("vision tensor " + name + " in " + tensor.file->path().string() + " is " + tensor.dtype +
                           "; preparation reads BF16, F16 or F32");
  return {std::move(name), std::move(tensor)};
}

// The prefix a safetensors checkpoint gives a tower's tensors: the one whose
// patch embedding it holds (vision::kCheckpointPrefixes); of none, MLX's,
// which a refusal then names.
std::string towerPrefix(const SafetensorsCheckpoint &checkpoint) {
  const auto holds = [&](std::string_view prefix) {
    return checkpoint.find(std::string(prefix) + "patch_embed.proj.weight") != nullptr;
  };
  const auto found = std::ranges::find_if(vision::kCheckpointPrefixes, holds);
  return found == std::ranges::end(vision::kCheckpointPrefixes) ? std::string("vision_tower.") : std::string(*found);
}

// A safetensors checkpoint's unquantized tower, under the prefix whose patch
// embedding it holds (vision::kCheckpointPrefixes). The patch embedding's
// order its shape tells: MLX's Conv3d weight [output, frame, patch-row,
// patch-col, channel], which preparation reorders, or transformers' [output,
// channel, frame, patch-row, patch-col], in the image's order already, or
// that weight flattened to [output, channel * frame * patch-row * patch-col]
// (mlx-community's Qwen4-35B-A3B conversions, equal to the release's Conv3d
// weight flattened, read 12-03), both of which the writer copies as stored.
void bindCheckpoint(const SafetensorsCheckpoint &checkpoint, const ops::VisionLayout &layout, Plan &plan) {
  const uint64_t p = layout.patchSize;
  const std::string mlxPrefix = "vision_tower.";
  const std::string prefix = towerPrefix(checkpoint);
  for (auto &s : plan.sections) {
    const std::string name = prefix + s.mlx.substr(mlxPrefix.size());
    // An EXL3 tower's matrices are trellis-packed, not scales-and-codes; this
    // path reads neither, and the source that decodes them is exl3.
    const auto stem = name.substr(0, name.rfind('.'));
    for (const auto &piece : {stem + ".trellis", stem + ".suh", stem + ".svh"})
      if (const SourceTensor *exl3 = checkpoint.find(piece))
        throw WeightStoreError("the vision tower is EXL3-quantized (" + piece + " in " + exl3->file->path().string() +
                               "); its installation records the vision source as exl3, which decodes the trellis");
    const SourceTensor &tensor = vision::checkpointTensor(checkpoint, name);
    const std::vector<uint64_t> mlxPatch{s.rows, 2, p, p, 3}, imagePatch{s.rows, 3, 2, p, p},
        flatPatch{s.rows, 3 * 2 * p * p};
    const bool matches = s.patch            ? tensor.shape == mlxPatch || tensor.shape == imagePatch ||
                                                  tensor.shape == flatPatch
                         : s.columns == 1 ? tensor.shape == std::vector<uint64_t>{s.rows}
                                          : tensor.shape == std::vector<uint64_t>{s.rows, s.columns};
    if (!matches) throw WeightStoreError("vision tensor shape mismatch: " + name);
    // A patch embedding in the image's order needs no reordering.
    if (s.patch && tensor.shape != mlxPatch) s.patch = false;
    s.inputs.push_back(input(name, tensor));
  }
}

// An EXL3 checkpoint's tower, under the prefix whose patch embedding it holds.
// Each section's weights as the checkpoint holds them: a dense tensor where it
// has one (its norms, biases, patch embedding, position table and its
// attention's qkv, which it stores beside the trellis), and the trellis's
// packed pieces where it has only that (the attention's output and the MLPs'
// and the merger's projections, which preparation's writer decodes and rounds
// to BF16). A dense weight is preferred over a trellis of the same module:
// the checkpoint's own value rather than a decode of it.
void bindExl3Checkpoint(const SafetensorsCheckpoint &checkpoint, const ops::VisionLayout &layout, Plan &plan) {
  const uint64_t p = layout.patchSize;
  const std::string mlxPrefix = "vision_tower.";
  const std::string prefix = towerPrefix(checkpoint);
  for (auto &s : plan.sections) {
    const std::string name = prefix + s.mlx.substr(mlxPrefix.size());
    if (s.columns == 1) {
      // A bias: dense only. A padded bias -- an MLP's up-projection's, which
      // the checkpoint stores one value per stored row -- holds the section's
      // rows first; the writer reads only those and zeros the rest.
      const auto &tensor = checkpoint.require(name);
      const std::vector<uint64_t> rows{s.rows}, stored{s.storedRows};
      if (tensor.shape != rows && !(s.storedRows > s.rows && tensor.shape == stored))
        throw WeightStoreError("vision tensor shape mismatch: " + name);
      s.inputs.push_back(input(name, tensor));
      continue;
    }
    const auto stem = name.substr(0, name.rfind('.'));
    if (const SourceTensor *dense = checkpoint.find(stem + ".weight")) {
      // The checkpoint's own value, preferred over a trellis decode of it. A
      // patch embedding's order its shape tells, as bindCheckpoint reads it.
      const std::vector<uint64_t> mlxPatch{s.rows, 2, p, p, 3}, imagePatch{s.rows, 3, 2, p, p},
          flatPatch{s.rows, 3 * 2 * p * p};
      const bool matches =
          s.patch ? dense->shape == mlxPatch || dense->shape == imagePatch || dense->shape == flatPatch
                  : dense->shape == std::vector<uint64_t>{s.rows, s.columns};
      if (!matches) throw WeightStoreError("vision tensor shape mismatch: " + stem + ".weight");
      if (s.patch && dense->shape != mlxPatch) s.patch = false;
      s.inputs.push_back(input(stem + ".weight", *dense));
      continue;
    }
    // The trellis's packed pieces, which preparation's writer decodes.
    const SourceTensor *trellis = checkpoint.find(stem + ".trellis");
    if (!trellis)
      throw WeightStoreError("vision tensor " + stem + ".weight is missing and no trellis " + stem +
                             ".trellis beside it: an EXL3 tower holds each matrix as one or the other");
    const SourceTensor &suh = checkpoint.require(stem + ".suh");
    const SourceTensor &svh = checkpoint.require(stem + ".svh");
    const SourceTensor &mul1 = checkpoint.require(stem + ".mul1");
    if (trellis->dtype != "I16" || suh.dtype != "F16" || svh.dtype != "F16" || mul1.dtype != "I32")
      throw WeightStoreError("an EXL3 tensor's pieces are an I16 trellis, F16 scales and an I32 mul1: " + stem);
    // The mul1 marker, not a multiplier: every trellis tensor of the mul1
    // codebook holds kMul1Multiplier, and one that does not is refused rather
    // than decoded silently under a codebook this does not have. The marker is
    // a value, which a checkpoint of headers alone does not hold, so it is read
    // only when the files hold values; headers alone check the structure.
    if (mul1.bytes != 4) throw WeightStoreError("an EXL3 tensor's mul1 is not a scalar: " + stem);
    if (checkpoint.holdsValues()) {
      uint32_t marker = 0;
      mul1.read(0, std::span(reinterpret_cast<uint8_t *>(&marker), 4));
      if (marker != exl3::kMul1Multiplier)
        throw WeightStoreError("an EXL3 tensor's mul1 marker is " + std::to_string(marker) +
                               "; this decodes the mul1 codebook only: " + stem);
    }
    // The slab's own geometry, [columns/16, rows/16, 16*bits + 8*half], and its scales
    // one per column and per row -- which also says which side is which: suh
    // runs along the tensor's columns (its inputs) and svh along its rows (its
    // outputs).
    if (trellis->shape.size() != 3 || trellis->shape[2] % 8)
      throw WeightStoreError("an EXL3 trellis is [columns/16, rows/16, 16*bits + 8*half]: " + stem);
    const uint32_t columns = uint32_t(trellis->shape[0]) * 16, rows = uint32_t(trellis->shape[1]) * 16;
    // The depth is 8 * k2, k2 = 2*bits + half: an even k2 an integer rate 1..8,
    // an odd k2 a half rate whose integer part is 1..3 (a depth-56 slab is 3.5).
    const uint32_t k2 = uint32_t(trellis->shape[2]) / 8;
    const bool half = k2 % 2 != 0;
    const uint32_t bits = half ? (k2 - 1) / 2 : k2 / 2;
    if (bits < 1 || bits > (half ? 3 : 8))
      throw WeightStoreError("an EXL3 tensor's bits must be 1 to 8, or 1 to 3 with a half bit: " + stem);
    if (suh.shape != std::vector<uint64_t>{columns} || svh.shape != std::vector<uint64_t>{rows})
      throw WeightStoreError("an EXL3 tensor's scales are one per column and per row of its trellis: " + stem);
    // The decode's geometry against the section's: whole 128x128 tiles (the
    // Hadamard's), at least the section's rows and columns, at most its stored
    // ones -- a quantization pads to whole tiles, and the writer drops the
    // padding, which the Hadamard mixes with the tensor's own last tile.
    if (rows % 128 || columns % 128 || rows < s.rows || columns < s.columns || rows > s.storedRows ||
        columns > s.storedColumns)
      throw WeightStoreError("an EXL3 tensor's " + std::to_string(rows) + "x" + std::to_string(columns) + " does not"
                          + " hold section " + name + "'s " + std::to_string(s.rows) + "x" + std::to_string(s.columns));
    s.exl3 = true;
    s.inputs.push_back({stem + ".trellis", {}, Exl3Tensor{*trellis, suh, svh, rows, columns, bits, half}});
  }
}

// The metadata of a clip qwen3vl_merger mmproj of this layout, with no
// deepstack block.
void requireMmprojMetadata(const GgufFile &gguf, const ops::VisionLayout &layout) {
  const GgufMetadata &metadata = gguf.metadata();
  if (metadata.architecture() != "clip" || metadata.stringValue("clip.projector_type") != "qwen3vl_merger")
    throw WeightStoreError("unsupported vision GGUF architecture");
  for (const auto &[key, expected] : std::initializer_list<std::pair<const char *, uint64_t>>{
           {"clip.vision.projection_dim", layout.outputHiddenSize},
           {"clip.vision.patch_size", layout.patchSize},
           {"clip.vision.embedding_length", layout.hiddenSize},
           {"clip.vision.feed_forward_length", layout.intermediateSize},
           {"clip.vision.block_count", layout.depth},
           {"clip.vision.attention.head_count", layout.heads},
           {"clip.vision.spatial_merge_size", layout.spatialMerge},
           {"clip.use_gelu", 1}})
    if (metadata.unsignedValue(key) != expected) throw WeightStoreError(std::string("vision metadata mismatch: ") + key);
  const auto epsilon = metadata.floatValue("clip.vision.attention.layer_norm_epsilon");
  if (!epsilon || !std::isfinite(*epsilon) || std::abs(*epsilon - SPLASH_VISION_NORM_EPSILON) > 1e-12)
    throw WeightStoreError("vision LayerNorm epsilon mismatch");
  for (const char *key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
    const auto values = gguf.numericArray(key);
    if (!values || values->size() != 3 ||
        !std::all_of(values->begin(), values->end(), [](double x) { return x == 0.5; }))
      throw WeightStoreError("vision image normalization mismatch");
  }
  // Each block must be declared: a deepstack block feeds the language model
  // through tensors this tower does not have.
  const auto deepstack = gguf.numericArray("clip.vision.is_deepstack_layers");
  if (!deepstack || deepstack->size() != layout.depth)
    throw WeightStoreError("vision metadata must list clip.vision.is_deepstack_layers per block");
  if (std::any_of(deepstack->begin(), deepstack->end(), [](double x) { return x != 0; }))
    throw WeightStoreError("vision deepstack layers are unsupported");
}

// GGUF: a qwen3vl_merger mmproj describing this tower, all of whose tensors
// preparation uses. The patch embedding is one [channel, patch-row,
// patch-col] weight per temporal frame (v.patch_embd.weight and .weight.1).
void bindMmproj(const GgufFile &gguf, const ops::VisionLayout &layout, Plan &plan) {
  requireMmprojMetadata(gguf, layout);
  const uint64_t p = layout.patchSize;
  std::set<std::string, std::less<>> used;
  for (auto &s : plan.sections) {
    for (uint32_t frame = 0; frame < (s.patch ? 2u : 1u); ++frame) {
      std::string name = s.gguf + (frame ? ".1" : "");
      const GgufTensor &t = gguf.require(name);
      const std::vector<uint64_t> shape = s.patch          ? std::vector<uint64_t>{p, p, 3, s.rows}
                                          : s.columns == 1 ? std::vector<uint64_t>{s.rows}
                                                           : std::vector<uint64_t>{s.columns, s.rows};
      if (t.dims != shape) throw WeightStoreError("vision tensor shape mismatch: " + name);
      const std::string dtype = ggmlTypeName(t.type);
      used.insert(name);
      s.inputs.push_back(input(std::move(name), {&gguf.source(), dtype, t.dims, t.offset, t.bytes}));
    }
  }
  std::string unused;
  for (const auto &t : gguf.tensors())
    if (!used.contains(t.name)) unused += (unused.empty() ? "" : ", ") + t.name;
  if (!unused.empty())
    throw WeightStoreError("mmproj tensors the vision tower does not use: " + unused + " (" +
                           gguf.source().path().string() + ")");
}

// The sections of the layout's tower's image.
Plan plan(const ops::VisionLayout &layout) {
  return layout.tower == ops::VisionTower::Inkling ? inklingVisionPlan(layout) : qwenPlan(layout);
}

} // namespace

// The source and the plan bound to it, which the image's writer shares.
struct VisionLoader::Planned {
  ops::VisionLayout layout;
  std::unique_ptr<SafetensorsCheckpoint> checkpoint;
  std::unique_ptr<WeightSource> mmproj;
  Plan plan;
  void checkUnchanged() const {
    if (checkpoint) checkpoint->checkUnchanged();
    else mmproj->checkUnchanged();
  }
};

VisionLoader::VisionLoader(const std::filesystem::path &directory, VisionSource source,
                           const ops::VisionLayout &layout, SourceContents contents) {
  requireVisionLayout(layout);
  auto planned = std::make_shared<Planned>();
  planned->layout = layout;
  planned->plan = plan(layout);
  const bool inkling = layout.tower == ops::VisionTower::Inkling;
  if (source == VisionSource::Safetensors) {
    planned->checkpoint = std::make_unique<SafetensorsCheckpoint>(directory, contents);
    if (inkling) bindInklingCheckpoint(*planned->checkpoint, layout, planned->plan);
    else bindCheckpoint(*planned->checkpoint, layout, planned->plan);
  } else if (source == VisionSource::Exl3) {
    // An EXL3 checkpoint is safetensors shards too: the same reader, and a
    // binder that resolves each matrix to its dense tensor or its trellis.
    planned->checkpoint = std::make_unique<SafetensorsCheckpoint>(directory, contents);
    bindExl3Checkpoint(*planned->checkpoint, layout, planned->plan);
  } else if (source == VisionSource::Gguf) {
    planned->mmproj = std::make_unique<WeightSource>(directory / "mmproj.gguf");
    const GgufFile mmproj(std::array<WeightSource *, 1>{planned->mmproj.get()}, contents);
    if (inkling) bindInklingMmproj(mmproj, layout, planned->plan);
    else bindMmproj(mmproj, layout, planned->plan);
  } else {
    throw WeightStoreError("only MLX, GGUF and EXL3 vision sources are written into images");
  }
  planned_ = std::move(planned);
}

VisionLoader::~VisionLoader() = default;

const ops::VisionLayout &VisionLoader::layout() const noexcept { return planned_->layout; }

const vision::Plan &VisionLoader::imagePlan() const noexcept { return planned_->plan; }

ImagePlan VisionLoader::image() const {
  return {"vision/model.bin", std::string(kVisionMagic), planned_->layout.depth, 0, planned_->plan.bytes,
          [planned = planned_](std::span<uint8_t> bytes, const metal::MetalBuffer &) {
            vision::writeVision(bytes, planned->plan);
            planned->checkUnchanged();
          },
          0, {}, vision::imageFormats(planned_->plan)};
}

void VisionLoader::check() const {
  const ImagePlan plan = image();
  const uint64_t bytes = plan.bytes;
  void *memory = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
  if (memory == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "cannot map the vision image");
  const std::unique_ptr<void, std::function<void(void *)>> mapped(memory, [bytes](void *m) { munmap(m, bytes); });
  plan.write(std::span<uint8_t>(static_cast<uint8_t *>(memory), bytes), {});
}


VisionTowerWeights loadVisionTowerWeights(metal::MetalBackend &backend, WeightImages &images,
                                          const VisionLoader &source) {
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  const ops::VisionLayout &layout = source.layout();
  VisionTowerWeights result;
  WeightFile file = images.load(source.image());
  result.tensors = layout.tower == ops::VisionTower::Inkling ? readInklingVision(file, layout, source.imagePlan())
                                                             : readQwenVision(file, layout);
  file.finish();
  result.files.push_back(file.record());
  result.actualAllocatedBytes =
      metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
  return result;
}

// The writer relies on the patch embedding's width, two frames of RGB
// patches for a Qwen tower and one of Inkling's, whose stored width only
// adds zero columns, and on padding that only adds rows or columns.
void requireVisionLayout(const ops::VisionLayout &layout) {
  const uint32_t frames = layout.tower == ops::VisionTower::Inkling ? 1 : 2;
  if (!layout.depth || !layout.hiddenSize || !layout.patchDimension || !layout.intermediateSize ||
      !layout.paddedIntermediateSize || !layout.mergedHiddenSize || !layout.outputHiddenSize || !layout.heads ||
      !layout.headDimension || !layout.positionGridSide || !layout.patchSize || !layout.spatialMerge ||
      layout.heads * layout.headDimension != layout.hiddenSize ||
      layout.paddedIntermediateSize < layout.intermediateSize ||
      layout.mergedHiddenSize != layout.hiddenSize * layout.spatialMerge * layout.spatialMerge ||
      layout.patchDimension != 3 * frames * layout.patchSize * layout.patchSize ||
      layout.paddedPatchDimension < layout.patchDimension ||
      (layout.tower == ops::VisionTower::Qwen && layout.paddedPatchDimension != layout.patchDimension))
    throw WeightStoreError("vision layout is inconsistent");
}

} // namespace splash::model
