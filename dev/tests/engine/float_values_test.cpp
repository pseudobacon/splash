// Reading a float weight of each ggml type as F32, and the conversions built on
// it.
//
// The point of this test is the width. A conversion handed the wrong stride does
// not fail -- it reads half the values as garbage and the other half as
// whatever follows -- so each one is checked against values whose BF16, F16 and
// F32 forms are known exactly, and against a pattern that would give a different
// answer under each wrong width.

#include "TestChecks.hpp"
#include "model/FloatValues.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

using namespace splash::model;
using splash::test::require;

namespace {

// Values chosen so that reading them at the wrong width, or as the wrong 16-bit
// form, gives a visibly different number: exponents spread across the range, and
// mantissas that BF16's 7 bits cannot hold but F16's 10 can.
constexpr float kValues[] = {0.0F,    1.0F,     -1.0F,    0.5F,      -0.25F,  1.5F,     -3.0F,
                             1023.5F, 0.0009765625F, -0.0009765625F, 65504.0F, 6.103515625e-5F,
                             1.0009765625F, -1.0009765625F, 1234.0F, -0.75F};

std::vector<uint8_t> asBfloat16(const float *values, size_t count) {
  std::vector<uint8_t> bytes(count * 2);
  for (size_t i = 0; i < count; ++i) {
    const uint16_t bits = roundBfloat16(values[i]);
    std::memcpy(bytes.data() + 2 * i, &bits, 2);
  }
  return bytes;
}

std::vector<uint8_t> asFloat16(const float *values, size_t count) {
  std::vector<uint8_t> bytes(count * 2);
  for (size_t i = 0; i < count; ++i) {
    const __fp16 half = static_cast<__fp16>(values[i]);
    std::memcpy(bytes.data() + 2 * i, &half, 2);
  }
  return bytes;
}

// A_log's own range: a GDN's decay is -exp(A_log), so values that overflow an
// exp are not what this tensor holds. The wide values above are for the other
// conversions, which do not exponentiate.
constexpr float kDecayValues[] = {-20.0F, -10.0F, -5.0F, -1.0F, 0.0F, -0.5F, -15.25F, -3.75F};

std::vector<uint8_t> asFloat32(const float *values, size_t count) {
  std::vector<uint8_t> bytes(count * 4);
  std::memcpy(bytes.data(), values, count * 4);
  return bytes;
}

} // namespace

int main() {
  constexpr size_t count = sizeof(kValues) / sizeof(kValues[0]);

  // The stride and the classifier.
  require(floatValueStride(ggml::kBF16) == 2, "bf16 is not two bytes");
  require(floatValueStride(ggml::kF16) == 2, "f16 is not two bytes");
  require(floatValueStride(ggml::kF32) == 4, "f32 is not four bytes");
  require(floatValue16(ggml::kBF16) && floatValue16(ggml::kF16) && !floatValue16(ggml::kF32),
          "the 16-bit classifier is wrong");
  std::cout << "stride and classifier: ok\n";

  // F16 to F32 is lossless, and that is the claim the whole approach rests on:
  // a value float16 holds exactly must come back exactly.
  for (float value : kValues) {
    const __fp16 half = static_cast<__fp16>(value);
    const float back = widenFloat16(static_cast<uint16_t>(std::bit_cast<unsigned short>(half)));
    require(back == static_cast<float>(half), "F16 to F32 was not lossless at " + std::to_string(value));
  }
  std::cout << "F16 to F32 is lossless: ok\n";

  // F16 to BF16 is NOT lossless, which is why values are widened and never
  // narrowed between the two. Stated as a test so the reason survives.
  {
    const float value = 1.0009765625F; // 1 + 2^-10, an F16 mantissa step
    const float narrowed = widenBfloat16(roundBfloat16(static_cast<float>(static_cast<__fp16>(value))));
    require(narrowed != value, "BF16 held an F16's mantissa, so the reason for widening is wrong");
  }
  std::cout << "F16 to BF16 loses mantissa, as expected: ok\n";

  // floatValue reads each type's values as themselves.
  const std::vector<uint8_t> bf16 = asBfloat16(kValues, count);
  const std::vector<uint8_t> f16 = asFloat16(kValues, count);
  const std::vector<uint8_t> f32 = asFloat32(kValues, count);
  for (size_t i = 0; i < count; ++i) {
    const float expected = static_cast<float>(static_cast<__fp16>(kValues[i]));
    require(floatValue(f16.data(), i, ggml::kF16) == expected, "F16 read wrong at " + std::to_string(i));
    require(floatValue(f32.data(), i, ggml::kF32) == kValues[i], "F32 read wrong at " + std::to_string(i));
    require(floatValue(bf16.data(), i, ggml::kBF16) == widenBfloat16(roundBfloat16(kValues[i])),
            "BF16 read wrong at " + std::to_string(i));
  }
  // A type that is not a float is refused rather than read as one.
  bool refused = false;
  try {
    static_cast<void>(floatValue(f32.data(), 0, 8 /* q8_0 */));
  } catch (const std::invalid_argument &) {
    refused = true;
  }
  require(refused, "a non-float type was read as a float");
  std::cout << "floatValue reads all three types and refuses others: ok\n";

  // The conversions, each against all three widths. A wrong stride would show up
  // as a value that is not the one expected.
  struct Case {
    uint32_t type;
    const std::vector<uint8_t> *bytes;
  };
  for (const Case &c : std::initializer_list<Case>{{ggml::kBF16, &bf16}, {ggml::kF16, &f16}, {ggml::kF32, &f32}}) {
    // widenValuesToFloat32
    {
      std::vector<uint8_t> out(count * 4, 0);
      widenValuesToFloat32(c.bytes->data(), count, c.type, out.data());
      for (size_t i = 0; i < count; ++i) {
        float value;
        std::memcpy(&value, out.data() + 4 * i, 4);
        require(value == floatValue(c.bytes->data(), i, c.type), "widenValuesToFloat32 differs at " +
                                                                     std::to_string(i));
      }
    }
    // centeredNorm: 1 + w
    {
      std::vector<uint8_t> out(count * 4, 0);
      centeredNorm(c.bytes->data(), count, c.type, out.data());
      for (size_t i = 0; i < count; ++i) {
        float value;
        std::memcpy(&value, out.data() + 4 * i, 4);
        require(value == 1.0F + floatValue(c.bytes->data(), i, c.type), "centeredNorm differs at " +
                                                                            std::to_string(i));
      }
    }
    // gdnDecay: -exp((double)logarithm), over A_log's own range
    {
      constexpr size_t decayCount = sizeof(kDecayValues) / sizeof(kDecayValues[0]);
      std::vector<uint8_t> decayBytes;
      if (c.type == ggml::kBF16)
        decayBytes = asBfloat16(kDecayValues, decayCount);
      else if (c.type == ggml::kF16)
        decayBytes = asFloat16(kDecayValues, decayCount);
      else
        decayBytes = asFloat32(kDecayValues, decayCount);
      std::vector<uint8_t> out(decayCount * 4, 0);
      gdnDecay(decayBytes.data(), decayCount, c.type, out.data());
      for (size_t i = 0; i < decayCount; ++i) {
        float value;
        std::memcpy(&value, out.data() + 4 * i, 4);
        const float expected =
            static_cast<float>(-std::exp(static_cast<double>(floatValue(decayBytes.data(), i, c.type))));
        require(value == expected, "gdnDecay differs at " + std::to_string(i));
      }
    }
    // transposeToFloat32: value c of row r at c * rows + r
    {
      constexpr uint64_t rows = 4, columns = count / 4;
      std::vector<uint8_t> out(rows * columns * 4, 0);
      transposeToFloat32(c.bytes->data(), rows, columns, c.type, out.data());
      for (uint64_t r = 0; r < rows; ++r)
        for (uint64_t cc = 0; cc < columns; ++cc) {
          float value;
          std::memcpy(&value, out.data() + 4 * (cc * rows + r), 4);
          require(value == floatValue(c.bytes->data(), r * columns + cc, c.type),
                  "transposeToFloat32 differs at row " + std::to_string(r));
        }
    }
  }
  std::cout << "all four conversions agree across BF16, F16 and F32: ok\n";

  // A non-finite GDN decay is refused rather than written.
  {
    const float large = 1000.0F; // exp of it overflows
    const std::vector<uint8_t> bytes = asFloat32(&large, 1);
    std::vector<uint8_t> out(4, 0);
    bool refused = false;
    try {
      gdnDecay(bytes.data(), 1, ggml::kF32, out.data());
    } catch (const std::runtime_error &) {
      refused = true;
    }
    require(refused, "a non-finite GDN decay was written");
  }
  std::cout << "a non-finite GDN decay is refused: ok\n";

  std::cout << "float weights read as F32 at every width\n";
  return 0;
}