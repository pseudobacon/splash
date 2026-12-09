// The EXL3 row encoder's agreement with Splash's own quantizer.
//
// runtime/model/Exl3Rows.hpp turns a range of an EXL3 tensor's decoded weights
// into native af4g64 rows. The fixture carries, per case, the packed input and
// the native rows a Python transcription of quantizeAffineGroup4 produces from
// it -- a transcription verified bit-exact against the C++ on 2350 real groups.
// So this checks the encoder against the rounding the repack already applies to
// a BF16 source, not against a re-derivation of it.
//
// The cases break the encoder where it can break: a whole first strip, a SECOND
// strip (the strip offset), rows part-way into a strip, a column window, and the
// transposed orientation of a routed expert. Getting a strip's rows from the
// wrong 128-row tile, or a column window from the wrong offset, fails here.
//
// Usage: exl3-rows-test [fixture]

#include "TestChecks.hpp"
#include "model/Exl3Rows.hpp"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace sm = splash::model;
using sm::exl3::Tensor;
using splash::test::require;

namespace {

struct FixtureTensor {
  std::string name;
  uint32_t bits = 0, rows = 0, columns = 0;
  uint32_t trellisWords = 0, suhWords = 0, svhWords = 0;
  std::vector<uint16_t> suh, svh, trellis;
};

struct Case {
  std::string name;
  uint32_t tensor = 0, first = 0, count = 0, column = 0, span = 0, columns = 0;
  std::vector<uint8_t> expected;
};

std::string readName(std::istream &in) {
  std::string name;
  int ch = 0;
  while ((ch = in.get()) != EOF) {
    if (ch == '\0') return name;
    name.push_back(char(ch));
  }
  throw std::runtime_error("a name is truncated");
}

uint32_t readU32(std::istream &in) {
  uint32_t value = 0;
  if (!in.read(reinterpret_cast<char *>(&value), sizeof(value))) throw std::runtime_error("a fixture is truncated");
  return value;
}

std::vector<uint16_t> readU16(std::istream &in, uint32_t count) {
  std::vector<uint16_t> words(count);
  if (count && !in.read(reinterpret_cast<char *>(words.data()), count * sizeof(uint16_t)))
    throw std::runtime_error("a fixture's words are truncated");
  return words;
}

} // namespace

int main(int argc, char **argv) {
  const std::string path = argc > 1 ? argv[1] : "dev/tests/fixtures/exl3-rows.bin";
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::cerr << "cannot open " << path << "\n";
    return 2;
  }

  char magic[4] = {0};
  in.read(magic, 4);
  require(std::string(magic, 4) == "SPLR", path + " is not an EXL3 rows fixture");

  const uint32_t tensorCount = readU32(in);
  require(tensorCount > 0, "the fixture holds no tensors");
  std::vector<FixtureTensor> tensors(tensorCount);
  for (FixtureTensor &t : tensors) {
    t.name = readName(in);
    t.bits = readU32(in);
    t.rows = readU32(in);
    t.columns = readU32(in);
    t.trellisWords = readU32(in);
    t.suhWords = readU32(in);
    t.svhWords = readU32(in);
    t.suh = readU16(in, t.suhWords);
    t.svh = readU16(in, t.svhWords);
    t.trellis = readU16(in, t.trellisWords);
    require(t.suhWords == t.columns && t.svhWords == t.rows,
            t.name + ": its scales do not match its sides");
    require(t.trellisWords == size_t(t.rows / 16) * (t.columns / 16) * 16 * t.bits,
            t.name + ": its trellis is not the size its sides and bits imply");
  }

  const uint32_t caseCount = readU32(in);
  require(caseCount > 0, "the fixture holds no cases");
  // ONE Tensor for every case, so they all share its address. The strip cache
  // must key on the packed pieces and not on the Tensor's address: the loader
  // hands it a Tensor by const reference, and all 256 routed experts of a layer
  // share a geometry, so an address-keyed cache would hand one expert's weights
  // to the next. Declaring the Tensor inside the loop would let the compiler
  // decide whether the addresses collide, which is not a test.
  Tensor source;
  for (uint32_t i = 0; i < caseCount; ++i) {
    Case c;
    c.name = readName(in);
    c.tensor = readU32(in);
    c.first = readU32(in);
    c.count = readU32(in);
    c.column = readU32(in);
    c.span = readU32(in);
    c.columns = readU32(in);
    require(c.tensor < tensorCount, c.name + ": names no tensor");
    const FixtureTensor &t = tensors[c.tensor];
    require(c.columns == t.columns, c.name + ": the case's columns are not its tensor's");
    require(c.count && c.first + c.count <= t.rows, c.name + ": its rows are out of bounds");
    require(c.column + c.span <= t.columns && c.span, c.name + ": its columns are out of bounds");

    const uint64_t rowBytes = sm::exl3::af4g64RowBytes(c.span);
    c.expected.resize(size_t(c.count) * rowBytes);
    if (!in.read(reinterpret_cast<char *>(c.expected.data()), c.expected.size()))
      throw std::runtime_error(c.name + ": its expected rows are truncated");

    source = Tensor{reinterpret_cast<const int16_t *>(t.trellis.data()), t.suh.data(), t.svh.data(), t.rows,
                    t.columns, t.bits};
    std::vector<uint8_t> got(size_t(c.count) * rowBytes, 0xEE);
    sm::exl3::rowsToAf4g64(source, c.first, c.count, c.column, c.span, got.data());

    size_t differing = 0;
    uint32_t at = 0;
    for (size_t b = 0; b < got.size(); ++b)
      if (got[b] != c.expected[b]) {
        if (!differing) at = uint32_t(b);
        ++differing;
      }
    require(!differing, c.name + ": " + std::to_string(differing) + " of " + std::to_string(got.size()) +
                                     " native bytes differ, first at " + std::to_string(at));
    std::cout << c.name << ": " << c.count << "x" << c.span << " native, " << got.size()
              << " bytes, identical\n";
  }

  std::cout << caseCount << " cases produce the reference's native rows\n";
  return 0;
}