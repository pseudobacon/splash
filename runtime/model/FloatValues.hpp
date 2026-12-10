#pragma once

// Reading a float weight of a ggml type as F32, and the conversions that turn a
// tensor's values into the F32 an image holds.
//
// Splash's safetensors planner was written when every checkpoint stored its
// floats as BF16, so these conversions took a bool saying "bfloat16, or F32".
// An EXL3 checkpoint stores 62,429 of its float tensors as float16 and 73 as
// bfloat16, and its own config declares bfloat16 -- so the dtype has to be
// carried per tensor rather than assumed, and a conversion handed the wrong
// width does not fail, it reads the wrong bits. Hence the type rather than a
// bool, and hence these living where a test can reach them.
//
// F16 to F32 is lossless: float16's 10 mantissa bits and 5 exponent bits embed
// exactly into float32's 23 and 8. F16 to BF16 is not -- BF16 keeps 7 mantissa
// bits against F16's 10 -- and Splash's rule is that loading never rounds a
// weight, so a value is widened, never narrowed between the two 16-bit forms.

#include "model/GgufFile.hpp"
#include "model/Bfloat16.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace splash::model {

// The float an F16's bits hold. __fp16 is arm64's, and Splash is Apple silicon.
[[nodiscard]] inline float widenFloat16(uint16_t bits) noexcept {
  return static_cast<float>(std::bit_cast<__fp16>(bits));
}

// How many bytes one value of `type` occupies.
[[nodiscard]] inline constexpr uint64_t floatValueStride(uint32_t type) noexcept {
  return type == ggml::kBF16 || type == ggml::kF16 ? 2 : 4;
}

// Whether `type` is one of the two 16-bit floats, as opposed to F32.
[[nodiscard]] inline constexpr bool floatValue16(uint32_t type) noexcept {
  return type == ggml::kBF16 || type == ggml::kF16;
}

// The F32 value of value `index` of a tensor of `type`.
[[nodiscard]] inline float floatValue(const uint8_t *values, uint64_t index, uint32_t type) {
  if (type == ggml::kBF16) {
    uint16_t bits;
    std::memcpy(&bits, values + 2 * index, 2);
    return widenBfloat16(bits);
  }
  if (type == ggml::kF16) {
    uint16_t bits;
    std::memcpy(&bits, values + 2 * index, 2);
    return widenFloat16(bits);
  }
  if (type != ggml::kF32) throw std::invalid_argument("not a float weight type: " + std::to_string(type));
  float value;
  std::memcpy(&value, values + 4 * index, 4);
  return value;
}

// `count` values of `type` widened to F32, back to back.
inline void widenValuesToFloat32(const uint8_t *values, uint64_t count, uint32_t type, uint8_t *to) {
  for (uint64_t i = 0; i < count; ++i) {
    const float value = floatValue(values, i, type);
    std::memcpy(to + 4 * i, &value, 4);
  }
}

// The F32 norms a checkpoint stores 1 below their multipliers: 1 + w.
inline void centeredNorm(const uint8_t *values, uint64_t count, uint32_t type, uint8_t *to) {
  for (uint64_t i = 0; i < count; ++i) {
    const float value = 1.0F + floatValue(values, i, type);
    std::memcpy(to + 4 * i, &value, 4);
  }
}

// `rows` rows of `columns` values of `type`, transposed: value c of row r at
// index c * rows + r.
inline void transposeToFloat32(const uint8_t *values, uint64_t rows, uint64_t columns, uint32_t type, uint8_t *to) {
  for (uint64_t r = 0; r < rows; ++r)
    for (uint64_t c = 0; c < columns; ++c) {
      const float value = floatValue(values, r * columns + c, type);
      std::memcpy(to + 4 * (c * rows + r), &value, 4);
    }
}

// The GDN decay of a checkpoint's A_log: float(-exp(double(A_log))). The
// conversion through double is what the kernels' own decay is computed with, and
// it rounds once, here.
inline void gdnDecay(const uint8_t *values, uint64_t count, uint32_t type, uint8_t *to) {
  for (uint64_t i = 0; i < count; ++i) {
    const float logarithm = floatValue(values, i, type);
    const auto decay = static_cast<float>(-std::exp(static_cast<double>(logarithm)));
    if (!std::isfinite(decay)) throw std::runtime_error("non-finite GDN decay");
    std::memcpy(to + 4 * i, &decay, 4);
  }
}

} // namespace splash::model