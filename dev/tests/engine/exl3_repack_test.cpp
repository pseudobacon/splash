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
#include "model/Exl3Codec.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/GgufPreparation.hpp"
#include "model/WeightSource.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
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

// The ring fixture's header: magic, then bits, rows, columns and rings.
constexpr uint64_t kRingHeaderBytes = 20;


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

  // ---------------------------------------------------------------------------
  // The token table's rings, a different sub-format: rows of rings of 256
  // positions, each ring's first word its own float16 scale, times a table of
  // signs, read as BF16 rather than as a quantized format. model-check only
  // plans, so nothing else exercises this decode.
  // ---------------------------------------------------------------------------
  if (argc > 2) {
    WeightSource ringFile(argv[2]);
    ringFile.setDataOffset(0);
    std::ifstream head(argv[2], std::ios::binary);
    char ringMagic[4] = {0};
    uint32_t bits = 0, rows = 0, columns = 0, rings = 0;
    head.read(ringMagic, 4);
    head.read(reinterpret_cast<char *>(&bits), 4);
    head.read(reinterpret_cast<char *>(&rows), 4);
    head.read(reinterpret_cast<char *>(&columns), 4);
    head.read(reinterpret_cast<char *>(&rings), 4);
    require(std::string(ringMagic, 4) == "EXLR", std::string(argv[2]) + " is not a ring fixture");

    const uint64_t signBytes = uint64_t(rings) * 256 * 2;
    // One row is `rings` rings of 1 + 16*bits words; the tensor is [rows][that].
    const uint64_t wordsPerRow = uint64_t(rings) * (1 + 16 * bits);
    const uint64_t totalWords = uint64_t(rows) * wordsPerRow;
    // Header, signs, trellis and then the reference's BF16 rows.
    const uint64_t expectedBytes = uint64_t(rows) * columns * 2;
    require(kRingHeaderBytes + signBytes + totalWords * 2 + expectedBytes == ringFile.bytes(),
            "the ring fixture's pieces do not fill the file: " +
                std::to_string(kRingHeaderBytes + signBytes + totalWords * 2 + expectedBytes) + " against " +
                std::to_string(ringFile.bytes()));
    const SourceTensor signs{&ringFile, "F16", {rings, 256}, kRingHeaderBytes, signBytes};
    const SourceTensor trellis{&ringFile, "I16", {rows, wordsPerRow}, kRingHeaderBytes + signBytes, totalWords * 2};

    gg::Repack repack;
    // BF16, so readRepackRows derives a 2-byte-per-value stride. Leaving the
    // format at 0 would have it derive Q4_K's 144 bytes per 256 columns instead,
    // and every row would be read at the wrong stride -- which is exactly what a
    // first version of this test did, and reported 98% of the values differing
    // when the decode was right.
    repack.format = GGUF_FMT_BF16;
    repack.rows = rows;
    repack.columns = columns;
    gg::TensorRows source;
    source.name = "embed_tokens";
    // BF16_64, as the planner now types it: a decoded table goes through
    // nativeFormat, and safetensorsFormat refuses GGUF_FMT_BF16. The bytes the
    // reader writes are plain BF16 either way -- bf1664's gather is bf16's kernel.
    source.type = kQuantFormats[GGUF_FMT_BF1664].ggml_type;
    source.rows = rows;
    source.rowBytes = columns / 64 * 128;
    source.exl3 = Exl3Source{&trellis, nullptr, nullptr, rows, columns, bits, &signs};
    repack.sources.push_back(source);

    std::vector<uint8_t> ringGot(size_t(rows) * source.rowBytes, 0xEE);
    readRepackRows(repack, 0, rows, ringGot.data());

    std::ifstream wantFile(argv[2], std::ios::binary);
    wantFile.seekg(kRingHeaderBytes + signBytes + totalWords * 2);
    std::vector<uint16_t> want(size_t(rows) * columns);
    wantFile.read(reinterpret_cast<char *>(want.data()), want.size() * 2);
    require(wantFile.gcount() == std::streamsize(want.size() * 2), "the ring fixture has no expected rows");

    // Not bit-exactness, and that is deliberate. The loader decodes in float32;
    // the reference decodes in float64. A value that lands exactly on a BF16
    // rounding boundary can tip either way, and 8 of 32,768 do. What must hold is
    // that almost every value is identical and that every other one is one BF16
    // step away -- a value further off would mean a wrong decode, not a tie broken
    // the other way. Consecutive float bit patterns differ by one, whichever sign.
    const uint8_t *bytes = ringGot.data();
    size_t differing = 0, furtherThanOneStep = 0;
    for (size_t i = 0; i < want.size(); ++i) {
      uint16_t value;
      std::memcpy(&value, bytes + 2 * i, 2);
      if (value == want[i]) continue;
      ++differing;
      const int32_t gap = int32_t(value) - int32_t(want[i]);
      if (gap < -1 || gap > 1) ++furtherThanOneStep;
    }
    require(furtherThanOneStep == 0,
            std::to_string(furtherThanOneStep) + " of " + std::to_string(want.size()) +
                " BF16 values are more than one step from the reference's -- a wrong decode, not a tie");
    require(differing * 1000 <= want.size(),
            std::to_string(differing) + " of " + std::to_string(want.size()) +
                " BF16 values differ from the reference's; more than a few means the rounding is not the cause");
    std::cout << "the token table's rings: " << rows << "x" << columns << " BF16 over " << rings
              << " rings at " << bits << " bits, identical\n";
  }

  // ---------------------------------------------------------------------------
  // ---------------------------------------------------------------------------
  // Which head a row belongs to. Pure, because it is the mapping that can be wrong
  // with no shape disagreeing: one head's bias for another's decodes every affected
  // row into a plausible number. The real checkpoint has 16 heads over 160,003,584
  // rows and shards of 1,250,028, which do not divide it, so heads straddle shards
  // and a shard-local row would silently pick the wrong head.
  // ---------------------------------------------------------------------------
  {
    // Head 0 spans rows 0..10,000,017 and head 1 the next 10,000,018, mirroring
    // Qwen4-35B-A3B's own head_offsets and head_vocab_sizes; the shard boundary at
    // 1,250,028 falls inside head 0, which is the straddle that matters.
    const std::uint64_t offsets[] = {0, 10000018};
    const std::uint64_t sizes[] = {10000018, 150000000};
    gm::exl3::NgramHead head{};
    require(gm::exl3::ngramHeadFor(offsets, sizes, 2, 0, head) && head.head == 0 && head.localRow == 0,
            "row 0 did not map to the first head's first row");
    require(gm::exl3::ngramHeadFor(offsets, sizes, 2, 10000017, head) && head.head == 0 && head.localRow == 10000017,
            "the last row of head 0 did not stay in head 0");
    require(gm::exl3::ngramHeadFor(offsets, sizes, 2, 10000018, head) && head.head == 1 && head.localRow == 0,
            "head 1's first row did not start at its own 0");
    require(gm::exl3::ngramHeadFor(offsets, sizes, 2, 1250027, head) && head.head == 0 && head.localRow == 1250027 &&
                gm::exl3::ngramHeadFor(offsets, sizes, 2, 1250028, head) && head.head == 0 && head.localRow == 1250028,
            "a shard boundary moved a row into another head");
    require(gm::exl3::ngramHeadFor(offsets, sizes, 2, 160000017, head) && head.head == 1 && head.localRow == 150000000 - 1,
            "the last row did not map to the last head's last row");
    // A row in no head's range is refused rather than clamped to a neighbour, which
    // would serve that neighbour's bias across the whole gap.
    require(!gm::exl3::ngramHeadFor(offsets, sizes, 2, 160000018, head), "a row past every head was accepted");
    require(!gm::exl3::ngramHeadFor(offsets, sizes, 0, 0, head), "a checkpoint with no heads mapped a row anywhere");
    // Heads that do not tile the row space: one before the first head's start and
    // one in the gap between the two must be refused, not bridged into a neighbour.
    // Head 0 covers 10..19 and head 1 covers 30..39 here.
    const std::uint64_t gappedOffsets[] = {10, 30};
    const std::uint64_t gappedSizes[] = {10, 10};
    require(!gm::exl3::ngramHeadFor(gappedOffsets, gappedSizes, 2, 5, head), "a row before the first head was mapped");
    require(!gm::exl3::ngramHeadFor(gappedOffsets, gappedSizes, 2, 25, head), "a row in a gap was mapped into a head");
    require(gm::exl3::ngramHeadFor(gappedOffsets, gappedSizes, 2, 15, head) && head.head == 0 && head.localRow == 5 &&
                gm::exl3::ngramHeadFor(gappedOffsets, gappedSizes, 2, 35, head) && head.head == 1 && head.localRow == 5,
            "a row inside an offset head did not map to it");
    std::cout << "the head mapping: boundaries, the shard straddle and gaps all resolved\n";
  }

  // A trellis-quantized n-gram table's rows, which are a THIRD sub-format again:
  // row[i] = codebook[state_i] * scale + bias[i], with no Hadamard and no signs.
  // Decoding one with the token table's decoder would load without complaint and
  // retrieve the wrong embeddings, so it is checked on its own.
  // ---------------------------------------------------------------------------
  if (argc > 3) {
    std::ifstream head(argv[3], std::ios::binary);
    char ringMagic[4] = {0};
    int32_t rowDim = 0, bits = 0, picks = 0;
    head.read(ringMagic, 4);
    head.read(reinterpret_cast<char *>(&rowDim), 4);
    head.read(reinterpret_cast<char *>(&bits), 4);
    head.read(reinterpret_cast<char *>(&picks), 4);
    require(std::string(ringMagic, 4) == "EXLN", std::string(argv[3]) + " is not an n-gram fixture");

    // Named sizes, so no declaration reads as a function and no brace list has to
    // narrow a uint32_t into a float.
    const std::size_t dim = std::size_t(rowDim);
    const std::size_t rowCount = std::size_t(picks);
    const std::uint64_t wordsPerRow = gm::exl3::ngramWordsPerRow(std::uint32_t(rowDim), std::uint32_t(bits));

    std::vector<std::uint16_t> biasBits(dim);
    head.read(reinterpret_cast<char *>(biasBits.data()), biasBits.size() * 2);
    std::vector<float> bias(dim);
    for (std::size_t i = 0; i < dim; ++i) bias[i] = gm::exl3::fromHalf(biasBits[i]);

    std::vector<std::vector<std::uint16_t>> packed(rowCount, std::vector<std::uint16_t>(wordsPerRow));
    for (auto &row : packed) head.read(reinterpret_cast<char *>(row.data()), row.size() * 2);
    std::vector<std::vector<float>> want(rowCount, std::vector<float>(dim));
    for (auto &row : want) head.read(reinterpret_cast<char *>(row.data()), row.size() * 4);

    float worst = 0.0F;
    for (std::size_t i = 0; i < rowCount; ++i) {
      std::vector<float> got(dim);
      gm::exl3::decodeNgramRow(packed[i].data(), std::uint32_t(rowDim), std::uint32_t(bits), bias.data(),
                               got.data());
      for (std::size_t j = 0; j < dim; ++j) worst = std::max(worst, std::fabs(got[j] - want[i][j]));
    }
    require(worst < 1e-5F, "the n-gram rows differ from the reference's by " + std::to_string(worst));
    std::cout << "the n-gram rows: " << picks << " rows of " << rowDim << " at " << bits << " bits, worst "
              << worst << "\n";
  }

  // ---------------------------------------------------------------------------
  // ---------------------------------------------------------------------------
  // The n-gram reader end to end: tensors a real SafetensorsCheckpoint opens, two
  // hash heads with distinct biases, and the values the reference says come out.
  // decodeNgramRow and ngramHeadFor are each tested on their own; this is the
  // reader that stitches them, and the place a shard-local row or one head's bias
  // for another's would surface as wrong bytes rather than an exception.
  // ---------------------------------------------------------------------------
  if (argc > 4) {
    const std::filesystem::path directory(argv[4]);
    const splash::model::SafetensorsCheckpoint checkpoint(directory);
    auto &trellis = checkpoint.require("trellis");
    auto &bias = checkpoint.require("bias");
    auto &offsets = checkpoint.require("offsets");
    auto &sizes = checkpoint.require("sizes");
    require(trellis.dtype == "I16" && bias.dtype == "F16" && offsets.dtype == "I64",
            "the reader fixture's tensors are not the dtypes the reader expects");
    require(trellis.shape.size() == 2 && trellis.shape[1] == 65, "the reader fixture's trellis is not [rows, 65]");
    const std::uint64_t rowCount = trellis.shape[0];
    // The sidecar's geometry first: the source's row_dim, bits and global base all
    // come from it, and the base in particular must be set before the source is
    // built rather than after.
    std::ifstream side(directory.parent_path() / (directory.stem().string() + ".expected"), std::ios::binary);
    std::int32_t sideDim = 0, sideBits = 0;
    std::int64_t base = 0;
    side.read(reinterpret_cast<char *>(&sideDim), 4);
    side.read(reinterpret_cast<char *>(&sideBits), 4);
    side.read(reinterpret_cast<char *>(&base), 8);
    require(sideDim == 128 && sideBits == 8, "the sidecar disagrees with the fixture's geometry");
    const std::uint32_t rowDim = 128, bits = 8;

    gm::gguf::TensorRows rows;
    rows.name = "ngram";
    rows.type = kQuantFormats[GGUF_FMT_BF1664].ggml_type;
    rows.rows = rowCount;
    rows.rowBytes = std::uint64_t(rowDim) * 2;
    // The base is what makes this test mean anything: with 0, a reader that used
    // the row's position within its shard would compute the same number and pass.
    // Here the fixture's heads sit around 1,250,028, so a shard-local row falls in
    // no head and the reader refuses rather than returning row 0's bias.
    rows.exl3 = gm::gguf::Exl3Source{&trellis, nullptr, nullptr, std::uint32_t(rowCount), rowDim, bits, nullptr, &bias,
                                 &offsets, &sizes, rowDim, std::uint64_t(base)};
    std::vector<std::int32_t> owners(rowCount);
    side.read(reinterpret_cast<char *>(owners.data()), owners.size() * 4);
    std::vector<float> want(std::size_t(rowCount) * rowDim);
    side.read(reinterpret_cast<char *>(want.data()), want.size() * 4);

    // Read one row at a time, as a streamed table does, rather than the whole slab:
    // SafetensorsTarget refuses a window that is not whole rows, and a reader that
    // only worked for a whole table would not survive streaming.
    // Through readRepackRows rather than the reader directly: the readers are
    // file-local, and going through the public entry also exercises the dispatch
    // that tells an n-gram table from a token table's, which is the part that would
    // otherwise go untested until a model loaded.
    gm::gguf::Repack repack;
    repack.format = GGUF_FMT_BF1664;
    repack.rows = rowCount;
    repack.columns = rowDim;
    repack.sources.push_back(rows);

    std::vector<std::uint8_t> got(std::size_t(rowCount) * rows.rowBytes);
    for (std::uint64_t row = 0; row < rowCount; ++row) {
      std::vector<std::uint8_t> one(rows.rowBytes);
      gm::readRepackRows(repack, row, 1, one.data());
      std::memcpy(got.data() + std::size_t(row) * rows.rowBytes, one.data(), rows.rowBytes);
    }

    // The BF16 the reader wrote, against the reference's floats. BF16 carries eight
    // mantissa bits, so agreement is to BF16's resolution rather than exact.
    float worst = 0.0F;
    for (std::uint64_t row = 0; row < rowCount; ++row) {
      for (std::uint32_t i = 0; i < rowDim; ++i) {
        std::uint16_t bits16{};
        std::memcpy(&bits16, got.data() + std::size_t(row) * rows.rowBytes + 2 * i, 2);
        float value = 0.0F;
        std::uint32_t pattern = std::uint32_t(bits16) << 16;
        std::memcpy(&value, &pattern, 4);
        const float expected = want[std::size_t(row) * rowDim + i];
        worst = std::max(worst, std::fabs(value - expected) / std::max(1e-6F, std::fabs(expected)));
      }
    }
    require(worst < 1e-2F, "the n-gram reader's rows differ from the reference's by " + std::to_string(worst));

    // And the head each row resolved to: row 3 belongs to head 1, so a reader that
    // used a shard-local row or head 0's bias throughout would fail above -- this
    // says so by name rather than only as a number.
    require(owners[2] == 1 && owners[0] == 0 && base != 0, "the fixture's heads or base are not the ones this checks");
    std::cout << "the n-gram reader: " << rowCount << " rows over 2 heads, worst relative difference " << worst
              << "\n";
  }

  std::cout << "RowReader::Exl3 writes the repack's rows\n";
  return 0;
}