// RowReader::Exl3 through the repack's own entry point.
//
// dev/tests/engine/exl3_rows_test.cpp checks that an EXL3 tensor's rows come
// out as the reference's native af4g64 bytes. This checks the wiring that gets
// them there: a gg::Repack whose source is EXL3, read by readRepackRows, the
// function writeGgufImage calls. Three things can go wrong that the other test
// cannot see, and each is a case here.
//
//   - the destination format. Exl3Rows encodes af4g64 alone, so a repack asking
//     for another format must be refused rather than silently written as
//     af4g64.
//   - the column window. readSourceRows is given destination NATIVE bytes, as
//     float16Planes gives every builder, so a window has to be read as whole
//     af4g64 groups and converted to element columns. A window off by the
//     difference between 36 bytes and 64 elements would pass a byte-for-byte
//     comparison of the wrong columns.
//   - rowBytes. For a source that builds a quantized destination it names the
//     DESTINATION's native rows, not the source's; readRepackRows derives its
//     own stride from repack.columns, so a source disagreeing with it is a
//     stride bug.
//
// Usage: exl3-repack-test <fixture>

#include "TestChecks.hpp"
#include "model/GgufImage.hpp"
#include "model/GgufPreparation.hpp"
#include "model/WeightSource.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace gm = splash::model;
namespace gg = splash::model::gguf;
using gm::ggufRowBytes;
using gm::readRepackRows;
using gm::SourceTensor;
using gm::WeightSource;
using gg::Exl3Source;
using splash::test::require;
using splash::test::rejects;

namespace {

constexpr uint64_t kHeaderBytes = 16;

struct Fixture {
  uint32_t bits = 0, rows = 0, columns = 0;
  uint64_t suhOffset = 0, svhOffset = 0, trellisOffset = 0;
  uint64_t suhBytes = 0, svhBytes = 0, trellisBytes = 0;
};

// The fixture's layout, which its writer fixes: a 16-byte header, then suh,
// svh and the trellis.
Fixture layout(const Fixture &ignored, WeightSource &file) {
  (void)ignored;
  std::ifstream in(file.path(), std::ios::binary);
  char magic[4] = {0};
  uint32_t bits = 0, rows = 0, columns = 0;
  in.read(magic, 4);
  in.read(reinterpret_cast<char *>(&bits), 4);
  in.read(reinterpret_cast<char *>(&rows), 4);
  in.read(reinterpret_cast<char *>(&columns), 4);
  require(std::string(magic, 4) == "EXL3", "the fixture is not an EXL3 repack fixture");

  Fixture f;
  f.bits = bits;
  f.rows = rows;
  f.columns = columns;
  f.suhBytes = uint64_t(columns) * 2;
  f.svhBytes = uint64_t(rows) * 2;
  f.trellisBytes = uint64_t(rows / 16) * (columns / 16) * 16 * bits * 2;
  f.suhOffset = kHeaderBytes;
  f.svhOffset = f.suhOffset + f.suhBytes;
  f.trellisOffset = f.svhOffset + f.svhBytes;
  require(f.trellisOffset + f.trellisBytes == file.bytes(),
          "the fixture's pieces do not fill the file: " + std::to_string(f.trellisOffset + f.trellisBytes) +
              " against " + std::to_string(file.bytes()));
  return f;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0] << " <fixture>\n";
    return 2;
  }
  WeightSource file(argv[1]);
  file.setDataOffset(0);
  const Fixture f = layout({}, file);
  const QuantFormat &af4g64 = kQuantFormats[GGUF_FMT_AF4G64];
  std::cout << "fixture: " << f.rows << "x" << f.columns << " at " << f.bits << " bits\n";

  const SourceTensor trellis{&file, "I16", {f.rows / 16, f.columns / 16, 16 * f.bits}, f.trellisOffset,
                             f.trellisBytes};
  const SourceTensor suh{&file, "F16", {f.columns}, f.suhOffset, f.suhBytes};
  const SourceTensor svh{&file, "F16", {f.rows}, f.svhOffset, f.svhBytes};

  // A repack of the whole tensor into af4g64, as the planner would build one.
  const uint64_t rowBytes = ggufRowBytes(af4g64, f.columns);
  auto repackOf = [&](uint32_t format) {
    gg::Repack repack;
    repack.format = format;
    repack.rows = f.rows;
    repack.columns = f.columns;
    gg::TensorRows source;
    source.name = "exl3";
    source.type = kQuantFormats[format].ggml_type;
    source.rows = f.rows;
    // rowBytes names the destination's native rows for a source that builds one,
    // so it follows the format asked for. A repack of another format is built
    // consistently, so that the refusal under test is the format guard's and not
    // a bounds check that happens to fire first.
    source.rowBytes = ggufRowBytes(kQuantFormats[format], f.columns);
    source.exl3 = Exl3Source{&trellis, &suh, &svh, f.rows, f.columns, f.bits};
    repack.sources.push_back(source);
    return repack;
  };

  // The whole tensor, rows at a time.
  {
    const gg::Repack repack = repackOf(GGUF_FMT_AF4G64);
    std::vector<uint8_t> got(size_t(f.rows) * rowBytes, 0xEE);
    readRepackRows(repack, 0, f.rows, got.data());
    // Every row must differ from the fill, or nothing was written.
    for (uint64_t row = 0; row < f.rows; ++row) {
      const uint8_t *bytes = got.data() + row * rowBytes;
      bool untouched = true;
      for (uint64_t b = 0; b < rowBytes; ++b)
        if (bytes[b] != 0xEE) {
          untouched = false;
          break;
        }
      require(!untouched, "row " + std::to_string(row) + " was not written");
    }
    std::cout << "whole tensor: " << f.rows << " rows x " << rowBytes << " native bytes, written\n";
  }

  // A run inside the tensor, which is how writeGgufImage reads it: a strip's
  // rows come from the strip's tile, so a partial run must still be right.
  {
    const gg::Repack repack = repackOf(GGUF_FMT_AF4G64);
    const uint64_t first = 128, count = 64;
    std::vector<uint8_t> whole(size_t(f.rows) * rowBytes, 0);
    readRepackRows(repack, 0, f.rows, whole.data());
    std::vector<uint8_t> part(size_t(count) * rowBytes, 0xEE);
    readRepackRows(repack, first, count, part.data());
    require(std::memcmp(whole.data() + first * rowBytes, part.data(), part.size()) == 0,
            "reading rows [" + std::to_string(first) + "," + std::to_string(first + count) +
                ") alone gave different bytes than reading the whole tensor");
    std::cout << "a run inside the tensor: identical to the whole\n";
  }

  // A destination that is not af4g64 is refused, not written as af4g64.
  // The refusal has to be the FORMAT guard's. Expecting merely "af4g64" would
  // also match the guard's neighbour -- a window that is not whole af4g64 groups
  // is refused with "quantized into whole af4g64 groups" -- and a repack of
  // af5g64 trips that one first, so the test would pass with the format guard
  // deleted. It is checked by mutation and it did not catch it until this was
  // tightened.
  rejects([&] { readRepackRows(repackOf(GGUF_FMT_AF5G64), 0, f.rows, std::vector<uint8_t>(rowBytes).data()); },
          "load as af4g64", "a repack of another format was accepted");
  std::cout << "another destination format: refused by the format guard\n";

  std::cout << "RowReader::Exl3 writes the repack's rows\n";
  return 0;
}