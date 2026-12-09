// The EXL3 codec's agreement with the reference decoder that validated the
// format (model/Exl3Codec.hpp).
//
// The fixture is real packed data from Qwen4-35B-A3B-exl3-4.17bpw, sliced so
// that a Hadamard tile stays whole, beside what a Python reference decoded from
// it. That reference was itself checked against an independent ~4-bit
// quantization of the same model -- worst correlation +0.9926 across every
// tensor family in the checkpoint -- so this is the port's parity against
// something already known right, not against a re-derivation.
//
// Seven cases cover every code path the checkpoint holds: 4-bit routed experts
// in each orientation and across two layers, 8-bit linear- and full-attention
// projections, the 5-bit head, and the 6-bit token table's rings. A codec that
// unpacks a ring wrongly, scatters a tile wrongly, rotates one side only, takes
// suh for svh, or rounds in float instead of float16 fails here.
//
// The fixture is dev/tests/fixtures/exl3-codec.bin, written by the reference
// implementation's own exporter; regenerate it rather than editing it.

#include "TestChecks.hpp"
#include "model/Exl3Codec.hpp"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using splash::model::exl3::decodeMul1;
using splash::model::exl3::fromHalf;
using splash::model::exl3::toHalf;
using splash::test::require;

namespace sm = splash::model;

namespace {

struct Case {
  std::string name;
  uint32_t bits = 0, rows = 0, columns = 0;
  uint32_t trellisWords = 0, suhWords = 0, svhWords = 0;
  std::vector<uint16_t> suh, svh, trellis;
  double sum = 0, sumSquares = 0, lowest = 0, highest = 0;
  std::vector<uint32_t> index;
  std::vector<float> expected;
};

bool readName(std::istream &in, std::string &out) {
  int ch = 0;
  while ((ch = in.get()) != EOF) {
    if (ch == '\0') return true;
    out.push_back(char(ch));
    if (out.size() > 63) throw std::runtime_error("a case's name is too long");
  }
  return false;
}

bool readCase(std::istream &in, Case &out) {
  if (!readName(in, out.name)) return false;
  uint32_t counts[6] = {0, 0, 0, 0, 0, 0};
  if (!in.read(reinterpret_cast<char *>(counts), sizeof(counts))) return false;
  out.bits = counts[0];
  out.rows = counts[1];
  out.columns = counts[2];
  out.trellisWords = counts[3];
  out.suhWords = counts[4];
  out.svhWords = counts[5];

  auto readU16 = [&in](uint32_t count) {
    std::vector<uint16_t> words(count);
    if (count && !in.read(reinterpret_cast<char *>(words.data()), count * sizeof(uint16_t)))
      throw std::runtime_error("a case's words are truncated");
    return words;
  };
  out.suh = readU16(out.suhWords);
  out.svh = readU16(out.svhWords);
  out.trellis = readU16(out.trellisWords);

  double aggregates[4] = {0, 0, 0, 0};
  if (!in.read(reinterpret_cast<char *>(aggregates), sizeof(aggregates))) return false;
  out.sum = aggregates[0];
  out.sumSquares = aggregates[1];
  out.lowest = aggregates[2];
  out.highest = aggregates[3];

  uint32_t sampled = 0;
  if (!in.read(reinterpret_cast<char *>(&sampled), sizeof(sampled))) return false;
  out.index.resize(sampled);
  if (sampled && !in.read(reinterpret_cast<char *>(out.index.data()), sampled * sizeof(uint32_t)))
    throw std::runtime_error("a case's sample indices are truncated");
  out.expected.resize(sampled);
  if (sampled && !in.read(reinterpret_cast<char *>(out.expected.data()), sampled * sizeof(float)))
    throw std::runtime_error("a case's samples are truncated");
  return true;
}

// The aggregates and the samples, against the reference's. A sum over a whole
// matrix cancels, so it is held to a relative bound; the samples are held
// element by element, which is what catches a layout a sum cannot see.
void requireAgrees(const std::string &name, const std::vector<float> &got, const Case &c) {
  require(got.size() == size_t(c.rows) * c.columns,
          name + ": decoded " + std::to_string(got.size()) + " values, expected " +
              std::to_string(size_t(c.rows) * c.columns));

  double sum = 0, sumSquares = 0, lowest = got[0], highest = got[0];
  for (float v : got) {
    sum += v;
    sumSquares += double(v) * v;
    lowest = std::min(lowest, double(v));
    highest = std::max(highest, double(v));
  }
  const double scale = std::max(1.0, std::fabs(c.sumSquares));
  require(std::fabs(sum - c.sum) <= 1e-5 * scale,
          name + ": the sum is " + std::to_string(sum) + ", the reference's " + std::to_string(c.sum));
  require(std::fabs(sumSquares - c.sumSquares) <= 1e-5 * scale,
          name + ": the sum of squares is off, " + std::to_string(sumSquares) + " against " +
              std::to_string(c.sumSquares));
  require(std::fabs(lowest - c.lowest) <= 1e-5, name + ": the smallest value differs");
  require(std::fabs(highest - c.highest) <= 1e-5, name + ": the largest value differs");

  float worst = 0;
  for (size_t i = 0; i < c.index.size(); ++i) {
    worst = std::max(worst, std::fabs(got[c.index[i]] - c.expected[i]));
    require(c.index[i] < got.size(), name + ": a sample index is past the end");
  }
  require(worst <= 1e-5f,
          name + ": a sampled value differs by " + std::to_string(worst) + " from the reference's");
  std::cout << name << ": " << c.bits << " bits " << c.rows << "x" << c.columns << ", " << c.index.size()
            << " samples, worst " << worst << "\n";
}

} // namespace

int main(int argc, char **argv) {
  const std::string path =
      argc > 1 ? argv[1] : "dev/tests/fixtures/exl3-codec.bin";

  // The codebook's own constants, so a wrong multiplier or bias is named here
  // rather than surfacing as a diffuse mismatch inside a matrix. A state's 16
  // bits land in [0x6400, 0x67FF], which as float16 is 1024.0 to 2047.0, and
  // the scale and bias carry that to about -3.46 to +3.47.
  require(decodeMul1(0) == toHalf(fromHalf(uint16_t(0x6400u)) * fromHalf(0x1EEEu) + fromHalf(0xC931u)),
          "the codebook of state 0 is not the accumulator through the scale and bias");
  require(std::fabs(decodeMul1(0) + 3.4578f) < 0.01f, "the codebook's low end is not where the constants put it");
  for (uint32_t state = 0; state < 65536u; state += 997u) {
    const float value = decodeMul1(uint16_t(state));
    require(std::isfinite(value), "the codebook produced a non-finite value");
    require(value >= -3.5f && value <= 3.5f, "the codebook left its range at state " + std::to_string(state));
  }
  std::cout << "codebook: ok\n";

  // The rotation is an involution: a tile carries 1/sqrt(128) on each side, so
  // A A = I. This is what catches a scale applied on one side only.
  {
    const auto applyA = [](std::vector<float> &tile) {
      sm::exl3::rotateTile128(tile.data(), 128);
      for (float &v : tile) v *= sm::exl3::kTileScale;
    };
    std::vector<float> tile(128 * 128);
    for (size_t i = 0; i < tile.size(); ++i) tile[i] = float((i * 37) % 251) - 125.0f;
    const std::vector<float> original = tile;
    applyA(tile);
    require(std::fabs(tile[0]) > 1.0f, "the rotation did nothing");
    applyA(tile);
    float worst = 0;
    for (size_t i = 0; i < tile.size(); ++i) worst = std::max(worst, std::fabs(tile[i] - original[i]));
    require(worst < 1e-2f, "the rotation is not an involution, off by " + std::to_string(worst));
  }
  std::cout << "hadamard: ok (A A = I on a 128x128 tile)\n";

  std::ifstream file(path, std::ios::binary);
  if (!file) {
    std::cerr << "cannot open " << path << "\n";
    return 2;
  }
  char magic[4] = {0};
  file.read(magic, 4);
  require(std::string(magic, 4) == "SPLX", path + " is not an EXL3 fixture");
  uint32_t count = 0;
  file.read(reinterpret_cast<char *>(&count), sizeof(count));
  require(count > 0, "the fixture holds no cases");

  for (uint32_t i = 0; i < count; ++i) {
    Case c;
    require(readCase(file, c), "a case is truncated");

    if (c.name == "embed6") {
      // The token table: its rows are rings of 256, so the count follows from
      // its columns, and suh holds the table of signs rather than a scale.
      const uint32_t rings = c.columns / 256;
      const uint32_t wordsPerRing = 1 + 256 * 6 / 16;
      std::vector<float> signs(c.suhWords);
      for (uint32_t j = 0; j < c.suhWords; ++j) signs[j] = fromHalf(c.suh[j]);
      std::vector<float> got(size_t(c.rows) * c.columns, 0.0f);
      for (uint32_t r = 0; r < c.rows; ++r)
        sm::exl3::decodeEmbedRow(reinterpret_cast<const uint16_t *>(c.trellis.data()) + size_t(r) * rings * wordsPerRing, rings, signs.data(),
                                 got.data() + size_t(r) * c.columns);
      requireAgrees(c.name, got, c);
      continue;
    }

    // decodeTensor takes the scales as the checkpoint stores them, float16
    // bits, and widens them itself.
    const std::vector<float> got =
        sm::exl3::decodeTensor(reinterpret_cast<const int16_t *>(c.trellis.data()), c.rows, c.columns, c.bits, c.suh.data(), c.svh.data());
    requireAgrees(c.name, got, c);
  }

  std::cout << count << " cases agree with the reference\n";
  return 0;
}