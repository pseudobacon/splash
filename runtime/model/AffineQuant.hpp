#pragma once

// A group of weights as MLX's affine quantization rounds it, and Splash's own
// native block for it.
//
// The quantizer lives here rather than beside the repack that first needed it
// because two things need it: the repack, which quantizes a BF16 source's rows
// into the images, and an EXL3 source, whose weights are decoded and then
// requantized into a native format the kernels already read. Both must round a
// group the same way, or the same weights land in different blocks depending on
// which path read them.

#include "model/Bfloat16.hpp"
#include "metal/abi/QuantFormat.h"
#include "model/GgufFile.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace splash::model {

// A group of 64 BF16 weights as MLX's affine quantization rounds it to 4 bits
// (mlx.core.quantize, its Metal kernel), in float, into a native af4g64
// block: the range runs from the minimum to the maximum or 0, whichever is
// greater, the end of the range farther from zero is the bias, the scale is
// adjusted so that 0 falls on a code unless that code is 0, each code is
// round((w - bias) / scale), halves away from zero, clamped to [0, 15], and
// scale and bias are stored as BF16. The loops have no early exit, so they
// vectorize; the sign of a zero minimum or maximum, which the order of a
// vector reduction may change, does not reach any output.
//
// `weights` is 64 BF16 values; `block` takes the format's block_bytes.
//
// A non-finite weight throws GgufError, as it did when this lived in the repack:
// model/ModelSizing.cpp and the planner's suites catch GgufError by type, and
// std::invalid_argument derives from logic_error rather than runtime_error, so
// any other type would slip past them.
inline void quantizeAffineGroup4(const uint8_t *weights, uint8_t *block) {
  std::array<float, 64> w;
  bool finite = true;
  for (size_t i = 0; i < w.size(); ++i) {
    uint16_t bits;
    std::memcpy(&bits, weights + 2 * i, 2);
    w[i] = widenBfloat16(bits);
    finite &= std::isfinite(w[i]);
  }
  if (!finite) throw GgufError("non-finite weight in a BF16 projection");
  float minimum = w[0], maximum = w[0];
  for (float value : w) {
    minimum = std::min(minimum, value);
    maximum = std::max(maximum, value);
  }
  maximum = std::max(0.0F, maximum);
  const bool minimumEdge = std::fabs(minimum) > std::fabs(maximum);
  float step = std::max((maximum - minimum) / 15.0F, 1e-7F);
  if (!minimumEdge) step = -step;
  const float edge = minimumEdge ? minimum : maximum;
  const float q0 = std::round(edge / step);
  float offset = 0.0F;
  if (q0 != 0.0F) {
    step = edge / q0;
    offset = edge;
  }
  std::array<uint8_t, 64> code;
  for (size_t i = 0; i < w.size(); ++i)
    code[i] = static_cast<uint8_t>(std::clamp(std::round((w[i] - offset) / step), 0.0F, 15.0F));
  const uint16_t scale = roundBfloat16(step), bias = roundBfloat16(offset);
  std::memcpy(block, &scale, 2);
  std::memcpy(block + 2, &bias, 2);
  for (size_t i = 0; i < w.size(); i += 2) block[4 + i / 2] = static_cast<uint8_t>(code[i] | code[i + 1] << 4);
}

// The weight an af4g64 block's code i holds: value = s * q + z
// (metal/abi/QuantFormat.h), with s and z the block's BF16 scale and bias and
// the codes a little-endian bit string of 4 bits per code, two to a byte, low
// nibble first.
[[nodiscard]] inline float dequantizeAffineGroup4(const uint8_t *block, uint32_t index) noexcept {
  uint16_t scaleBits = 0, biasBits = 0;
  std::memcpy(&scaleBits, block, 2);
  std::memcpy(&biasBits, block + 2, 2);
  const uint8_t byte = block[4 + index / 2];
  const float code = float((index % 2) == 0 ? (byte & 0x0F) : (byte >> 4));
  return widenBfloat16(scaleBits) * code + widenBfloat16(biasBits);
}

} // namespace splash::model