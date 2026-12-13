#pragma once

// An EXL3 tensor's weights as the native rows Splash's kernels read.
//
// Splash reads an EXL3 checkpoint by decoding its weights and requantizing them
// into a format its kernels already read, so an EXL3 tensor is a *source* and
// not a runtime format: model/Exl3Codec.hpp decodes it to the original-basis
// weights and this turns a range of those into native af4g64 rows, the same
// rounding the repack applies to a BF16 source's rows (model/AffineQuant.hpp).
// Two paths rounding a group the same way is the point: the same weights must
// land in the same blocks whichever source read them.
//
// Why a strip and not a row. EXL3's weights are carried in a Hadamard-rotated
// basis, and the rotation is two-sided: a tile of 128 rows and 128 columns is
// transformed on both axes, so one row's weights cannot be produced without its
// other 127 neighbours'. The slab does not store rows together either -- tile
// (kt, nt) sits at kt * (rows/16) + nt, so one row is scattered across every
// column tile. A strip of 128 rows is therefore the smallest thing that can be
// decoded, and it is cached, because the loader reads a weight's rows in runs
// and a run shorter than a strip would otherwise decode it again each time.

#include "metal/abi/QuantFormat.h"
#include "model/AffineQuant.hpp"
#include "model/Bfloat16.hpp"
#include "model/Exl3Codec.hpp"
#include "model/GgufImageLayout.hpp"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace splash::model::exl3 {

// The rows of the routed experts, which is what this encodes for: 4 bits in
// groups of 64, the format the MLX-4bit checkpoints Splash serves today are in
// and the one MoeShape::int8Experts takes.
inline constexpr uint32_t kFormat = GGUF_FMT_AF4G64;

// The native bytes of af4g64 rows of `columns` weights, as
// GgufImageLayout.hpp's rule states them: whole blocks per row.
[[nodiscard]] inline constexpr uint64_t af4g64RowBytes(uint64_t columns) noexcept {
  return columns / kQuantFormats[kFormat].block_elements * kQuantFormats[kFormat].block_bytes;
}

// One EXL3 tensor's packed pieces. The scales are the checkpoint's float16
// bits, not widened floats: decodeTensor widens them, and a caller that
// pre-widened them would have its values read as bit patterns.
struct Tensor final {
  const int16_t *trellis = nullptr;  // [columns/16, rows/16, 16*bits + 8*half]
  const uint16_t *suh = nullptr;     // [columns], one scale per input column
  const uint16_t *svh = nullptr;     // [rows], one scale per output row
  uint32_t rows = 0;                 // N
  uint32_t columns = 0;              // K
  uint32_t bits = 0;                 // the trellis's integer bits per weight
  bool half = false;                 // a half bit per weight on top of bits (3.5, etc.)
};

namespace detail {

// The strip decoded last. One entry, because the loader reads a weight's rows
// forward and a strip is reused by the runs inside it; a weight's rows are read
// before the next weight's, so one entry is the whole working set.
//
// What identifies a strip is the packed pieces and the geometry, NOT the
// Tensor's address: a caller passes a Tensor by const reference, and two
// different tensors built in the same scope land on the same stack address, so
// keying on &tensor would hand one tensor's weights to the next. The trellis
// pointer is the stable part -- it points into a source that outlives the model
// -- and the geometry says whether it is the same tensor read differently.
struct StripCache {
  const int16_t *trellis = nullptr;
  const uint16_t *suh = nullptr;
  const uint16_t *svh = nullptr;
  uint32_t rows = 0, columns = 0, bits = 0;
  bool half = false;
  uint32_t stripRow = 0;
  std::vector<float> weights;  // 128 * columns
};

inline StripCache &stripCache() noexcept {
  static thread_local StripCache cache;
  return cache;
}

// The strip of 128 rows beginning at `stripRow`, decoded, rotated and scaled --
// from the cache when it holds that strip.
[[nodiscard]] inline const std::vector<float> &strip(const Tensor &tensor, uint32_t stripRow) {
  StripCache &cache = stripCache();
  const bool held = cache.trellis == tensor.trellis && cache.suh == tensor.suh && cache.svh == tensor.svh &&
                    cache.rows == tensor.rows && cache.columns == tensor.columns && cache.bits == tensor.bits &&
                    cache.half == tensor.half && cache.stripRow == stripRow &&
                    cache.weights.size() == size_t(128) * tensor.columns;
  if (held) return cache.weights;

  std::vector<float> suhWide(tensor.columns), svhWide(128);
  for (uint32_t i = 0; i < tensor.columns; ++i) suhWide[i] = fromHalf(tensor.suh[i]);
  for (uint32_t i = 0; i < 128; ++i) svhWide[i] = fromHalf(tensor.svh[stripRow + i]);

  cache.trellis = tensor.trellis;
  cache.suh = tensor.suh;
  cache.svh = tensor.svh;
  cache.rows = tensor.rows;
  cache.columns = tensor.columns;
  cache.bits = tensor.bits;
  cache.half = tensor.half;
  cache.stripRow = stripRow;
  cache.weights.assign(size_t(128) * tensor.columns, 0.0f);
  decodeRotatedRows(tensor.trellis, tensor.rows, tensor.columns, tensor.bits, tensor.half, stripRow, stripRow + 128,
                    cache.weights.data());
  reconstructRows(cache.weights.data(), 128, tensor.columns, suhWide.data(), svhWide.data());
  return cache.weights;
}

} // namespace detail

// Writes rows [first, first + count) of `tensor`, columns [column, column +
// span), as native af4g64 rows back to back into `to`, which holds
// count * af4g64RowBytes(span) bytes.
//
// `column` and `span` are whole groups of 64 and, because the rotation's tiles
// are 128 wide, whole tiles: a column window inside one 128 tile cannot be
// decoded without its tile's other columns, so a window that straddles tiles is
// refused rather than decoded wrongly. Every row is decoded over all of its
// columns; the window is taken afterwards.
inline void rowsToAf4g64(const Tensor &tensor, uint64_t first, uint64_t count, uint64_t column, uint64_t span,
                         uint8_t *to) {
  constexpr uint32_t kGroup = 64, kTile = 128;
  const QuantFormat &format = kQuantFormats[kFormat];
  if (tensor.rows % kTile || tensor.columns % kTile)
    throw std::invalid_argument("EXL3's Hadamard tiles are 128x128, so both sides must be whole tiles");
  if (tensor.bits < 1 || tensor.bits > (tensor.half ? 3 : 8))
    throw std::invalid_argument("an EXL3 tensor's bits must be 1 to 8, or 1 to 3 with a half bit");
  if (!tensor.trellis || !tensor.suh || !tensor.svh) throw std::invalid_argument("an EXL3 tensor is missing a piece");
  if (first > tensor.rows || count > tensor.rows - first) throw std::invalid_argument("EXL3 rows are out of bounds");
  if (column % kTile || span == 0 || span % kTile || column > tensor.columns || span > tensor.columns - column)
    throw std::invalid_argument("an EXL3 column window must be whole 128-column tiles inside the tensor");

  const uint64_t rowBytes = af4g64RowBytes(span);
  const uint64_t groups = span / kGroup;
  std::vector<uint8_t> groupBytes(format.block_elements * 2);  // the group's weights as bf16

  for (uint64_t row = 0; row < count; ++row) {
    const uint32_t stripRow = uint32_t(first + row) / kTile * kTile;
    const std::vector<float> &weights = detail::strip(tensor, stripRow);
    const float *source = weights.data() + (size_t(first + row - stripRow)) * tensor.columns;
    uint8_t *destination = to + row * rowBytes;
    for (uint64_t g = 0; g < groups; ++g) {
      const uint64_t at = column + g * kGroup;
      for (uint32_t i = 0; i < format.block_elements; ++i) {
        const uint16_t bits = roundBfloat16(source[at + i]);
        std::memcpy(groupBytes.data() + 2 * i, &bits, 2);
      }
      quantizeAffineGroup4(groupBytes.data(), destination + g * format.block_bytes);
    }
  }
}

} // namespace splash::model::exl3