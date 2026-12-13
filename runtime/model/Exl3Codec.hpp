#pragma once

// The EXL3 weight format, decoded to the original-basis weights.
//
// EXL3 is ExLlamaV3's serialized quantization: a trellis-packed tensor whose
// weights are read back through a procedural codebook, with the scales held
// apart and the whole matrix carried in a Hadamard-rotated basis. Splash reads
// one as a weight *source*: this decodes a tensor to dense weights, and the
// caller requantizes them into the native format the images hold.
//
// Everything here is written from ExLlamaV3's own MIT-licensed source
// (turboderp-org/exllamav3 at ca5270c4b842876ddbe9a28594fbb6eac516cdf2, the
// revision mlxl3 pinned during its own port), not from any GPL code:
//
//   exllamav3/exllamav3_ext/quant/exl3_dq.cuh   the funnel-shift state unpack
//   exllamav3/exllamav3_ext/quant/codebook.cuh  decode_3inst<2>, the mul1 codebook
//   exllamav3/modules/quant/exl3_lib/quantize.py   tensor_core_perm, the tile order
//   exllamav3/modules/quant/exl3_lib/ngram_codec.py  the tail-biting ring
//   exllamav3/exllamav3_ext/quant/reconstruct.cu  "emits W = diag(suh) . H128 .
//     W_hat . H128 . diag(svh) (per 128x128 tile, 1/sqrt(128) per side), i.e.
//     the ORIGINAL-basis weights"
//
// The layout this reads, measured on the checkpoint it was written for
// (Qwen4-35B-A3B-exl3-4.17bpw) and confirmed on both tensor orientations:
//
//   trellis  [K/16, N/16, 16*bits]  int16, one 16x16 tile per entry
//   suh      [K]  float16, the per-input-column scale
//   svh      [N]  float16, the per-output-row scale
//   mul1     scalar int32, the codebook's marker; every quantized tensor of
//            that checkpoint carries one, so mul1 is the only codebook here
//
// and, per 128x128 tile, with A = H128/sqrt(128):
//
//   W = (A . W_hat . A) * svh[:, row] * suh[None, column]
//
// suh runs along K and svh along N; their lengths say so, and the other
// assignment is not even dimensionally possible on a non-square tensor.
//
// One tensor in a checkpoint does not follow this: the token table. Its rows
// are rings of 256 positions in exllamav3's ngram_codec form, with the ring's
// own float16 scale in the ring's first word, a Hadamard over the ring, and a
// table of signs. decodeEmbedRow reads those.

#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace splash::model::exl3 {

// The mul1 codebook's multiplier and its two float16 constants, as
// codebook.cuh's decode_3inst<2> holds them.
inline constexpr uint32_t kMul1Multiplier = 0x83DCD12Du;
inline constexpr uint32_t kMul1Accumulator = 0x6400u;  // 1024.0 .. 2047.0
inline constexpr uint16_t kMul1ScaleBits = 0x1EEEu;    // 0.006762
inline constexpr uint16_t kMul1BiasBits = 0xC931u;     // -10.383

// 1/sqrt(128), reconstruct.cu's r_scale, which it applies on EACH side of a
// tile. A tile therefore carries it squared: 1/128.
inline constexpr float kHadamardScale = 0.08838834764831845f;
inline constexpr float kTileScale = kHadamardScale * kHadamardScale;

// ---------------------------------------------------------------------------
// float16
// ---------------------------------------------------------------------------

// The float a float16's bits hold. EXL3's scales and the codebook's result are
// both float16, so the codec reads and rounds in it rather than in a wider
// type; _Float16 is what runtime/ane/Program.hpp already carries constants in.
[[nodiscard]] inline float fromHalf(uint16_t bits) noexcept {
  _Float16 value;
  std::memcpy(&value, &bits, sizeof(value));
  return float(value);
}

// value as a float16, ties to even as the hardware rounds. The codebook's
// result and every scale it multiplies are float16, so this rounding is part
// of the format rather than an optimization: decoding in float and rounding
// once at the end does not reproduce a checkpoint.
[[nodiscard]] inline float toHalf(float value) noexcept {
  _Float16 rounded = _Float16(value);
  return float(rounded);
}

// decode_3inst<2>: the state's 16 bits through the multiplier, a byte sum with
// an accumulator, and one fused multiply-add in float16.
[[nodiscard]] inline float decodeMul1(uint16_t state) noexcept {
  const uint32_t product = uint32_t(state) * kMul1Multiplier;
  const uint32_t sum = (product & 0xFFu) + ((product >> 8) & 0xFFu) + ((product >> 16) & 0xFFu) +
                       ((product >> 24) & 0xFFu) + kMul1Accumulator;
  const float value = fromHalf(uint16_t(sum));
  return toHalf(value * fromHalf(kMul1ScaleBits) + fromHalf(kMul1BiasBits));
}

// ---------------------------------------------------------------------------
// the tile permutation
// ---------------------------------------------------------------------------

// quantize.py's tensor_core_perm: for each of a tile's 256 packed positions,
// the row-major index it belongs to. A tile's positions are read in the lane
// order the encoder's tensor-core layout uses, so the decoder scatters them.
[[nodiscard]] inline const std::vector<uint32_t> &tensorCorePerm() noexcept {
  static const std::vector<uint32_t> permutation = [] {
    std::vector<uint32_t> perm(256);
    for (uint32_t t = 0; t < 32; ++t) {
      const uint32_t r0 = (t % 4) * 2, r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9;
      const uint32_t c0 = t / 4, c1 = c0 + 8;
      perm[t * 8 + 0] = r0 * 16 + c0;
      perm[t * 8 + 1] = r1 * 16 + c0;
      perm[t * 8 + 2] = r2 * 16 + c0;
      perm[t * 8 + 3] = r3 * 16 + c0;
      perm[t * 8 + 4] = r0 * 16 + c1;
      perm[t * 8 + 5] = r1 * 16 + c1;
      perm[t * 8 + 6] = r2 * 16 + c1;
      perm[t * 8 + 7] = r3 * 16 + c1;
    }
    return perm;
  }();
  return permutation;
}

// ---------------------------------------------------------------------------
// the state unpack (exl3_dq.cuh)
// ---------------------------------------------------------------------------

// One tile's 256 packed words as its 256 raw states.
//
// dq<bits,cb>'s, for position t of a ring of 256:
//
//   b0 = t*bits + bits - 16 + 256*bits ; b1 = b0 + 16
//   i0 = b0/32 ; i1 = (b1-1)/32 ; s0 = (i1+1)*32 - b1
//   a = words[i0 % (bits*256/32)] ; b = words[i1 % (bits*256/32)]
//   state = funnelshift_r(b, a, s0) & 0xffff
//
// The ring is bits*8 uint32 words -- 256 positions at `bits` each -- and it
// wraps, which is what the modulo is for. A shift of 32 brings the high word
// down whole, so the pair is merged into 64 bits first.
inline void unpackTile(const uint16_t *tile, uint32_t bits, uint16_t *states) {
  const uint32_t wordsPerRing = bits * 8;  // bits*256/32
  // decodeRotated refuses a width outside 1..8, which is what keeps this bound.
  if (bits < 1 || bits > 8) throw std::invalid_argument("an EXL3 tile is 1 to 8 bits wide");
  uint32_t words[64];
  for (uint32_t i = 0; i < wordsPerRing; ++i) {
    const uint16_t low = tile[2 * i], high = tile[2 * i + 1];
    words[i] = uint32_t(low) | (uint32_t(high) << 16);  // little-endian, as stored
  }
  for (uint32_t t = 0; t < 256; ++t) {
    const uint32_t b0 = t * bits + bits - 16 + 256 * bits;
    const uint32_t b1 = b0 + 16;
    const uint32_t i0 = b0 / 32, i1 = (b1 - 1) / 32;
    const uint32_t shift = (i1 + 1) * 32 - b1;
    const uint64_t merged = (uint64_t(words[i0 % wordsPerRing]) << 32) | uint64_t(words[i1 % wordsPerRing]);
    states[t] = uint16_t((merged >> shift) & 0xFFFFu);
  }
}

// One tile's 256 packed words as its 256 raw states, at a half-integer rate
// (bits + 0.5, mul1 codebook only): dq8_half's scalar equivalent, walked the
// way frac.cu's unpack_trellis_frac_kernel does. Even ring positions add `bits`
// bits and odd positions `bits + 1`, so a tile spans 256*bits + 128 ring bits
// (8*bits + 4 uint32 words) and position i's 16-bit window is ring bits
// [S(i) - 16, S(i)) read MSB first, S(i) the prefix sum of those widths, the
// ring wrapping tail-biting. This is the same window convention unpackTile reads
// at an integer rate -- little-endian words, ring bit 0 at word 0's MSB -- so
// decodeRotatedRows picks either by `half` and the rest of the decode is shared.
inline void unpackTileHalf(const uint16_t *tile, uint32_t bits, uint16_t *states) {
  const uint32_t ringBits = 256 * bits + 128;    // R = 256 * (bits + 0.5)
  const uint32_t wordsPerRing = ringBits / 32;   // 8*bits + 4 uint32 per tile
  // decodeRotatedRows refuses a half width outside 1..3, which keeps this bound.
  if (bits < 1 || bits > 3) throw std::invalid_argument("an EXL3 half-bit tile is 1.5 to 3.5 bits wide");
  uint32_t words[64];
  for (uint32_t i = 0; i < wordsPerRing; ++i) {
    const uint16_t low = tile[2 * i], high = tile[2 * i + 1];
    words[i] = uint32_t(low) | (uint32_t(high) << 16);  // little-endian, as stored
  }
  uint32_t s = 0;  // S(i), the prefix sum of D(j) = bits + (j & 1)
  for (uint32_t t = 0; t < 256; ++t) {
    s += bits + (t & 1);                    // S(t) = D(0) + ... + D(t)
    int32_t start = int32_t(s) - 16;        // the window is ring bits [S(t) - 16, S(t))
    start %= int32_t(ringBits);             // wrap the tail-biting ring into [0, R)
    if (start < 0) start += int32_t(ringBits);
    const uint32_t wi = uint32_t(start) >> 5, o = uint32_t(start) & 31;
    const uint64_t v = (uint64_t(words[wi]) << 32) | uint64_t(words[(wi + 1) % wordsPerRing]);
    states[t] = uint16_t((v >> (48 - o)) & 0xFFFFu);  // MSB first, as frac.cu's frac_window
  }
}

// ---------------------------------------------------------------------------
// the Hadamard
// ---------------------------------------------------------------------------

// The natural-order Sylvester butterfly, in place over n values: H[i][j] =
// (-1)^popcount(i and j), which is what reconstruct.cu's "natural-order
// Sylvester butterfly (symmetric, so column-then-row order is H W H)" reuses.
// H H^T = n I, so scaling by 1/sqrt(n) each side makes A an involution.
inline void hadamardInPlace(float *values, uint32_t n) noexcept {
  for (uint32_t stride = 1; stride < n; stride <<= 1) {
    for (uint32_t block = 0; block < n; block += stride << 1) {
      for (uint32_t i = block; i < block + stride; ++i) {
        const float a = values[i], b = values[i + stride];
        values[i] = a + b;
        values[i + stride] = a - b;
      }
    }
  }
}

// A 128x128 tile of a matrix, both sides rotated: A . tile . A, A = H128/r.
// rows and columns are the tile's own 128, so the caller passes a strip of
// whole 128-row blocks and a whole 128-column window.
inline void rotateTile128(float *tile, uint32_t leading) noexcept {
  for (uint32_t row = 0; row < 128; ++row) hadamardInPlace(tile + row * leading, 128);
  float column[128];
  for (uint32_t col = 0; col < 128; ++col) {
    for (uint32_t row = 0; row < 128; ++row) column[row] = tile[row * leading + col];
    hadamardInPlace(column, 128);
    for (uint32_t row = 0; row < 128; ++row) tile[row * leading + col] = column[row];
  }
}

// ---------------------------------------------------------------------------
// the reconstruction
// ---------------------------------------------------------------------------

// The rotated-basis matrix of a trellis tensor, [N, K].
//
// `trellis` is the checkpoint's slab in its own order, [K/16, N/16, 16*bits]
// int16: its first dimension counts the tensor's COLUMNS, so tile (kt, nt) sits
// at kt * (N/16) + nt and lands at columns [kt*16, kt*16+16), rows
// [nt*16, nt*16+16). Reading the two dimensions the other way round runs off
// the end of the slab on any tensor that is not square.
//
// The rotated-basis weights of rows [rowBegin, rowEnd) over all of a tensor's
// columns, into `out` of (rowEnd - rowBegin) * columns.
//
// A row range exists because the loader reads a weight a strip of rows at a
// time and the slab does not store rows together: tile (kt, nt) sits at
// kt * (rows/16) + nt, so one row's weights are scattered across every column
// tile. Decoding a strip therefore reads whole tiles, and a strip must be a
// whole number of 16-row tiles for the tiles to land where they belong.
//
// The pointers are typed rather than void because the slab and the two scales
// are three different integer widths of the same 16 bits, and a caller that
// widened a scale before passing it would otherwise compile and decode noise.
inline void decodeRotatedRows(const int16_t *trellis, uint32_t rows, uint32_t columns, uint32_t bits, bool half,
                              uint32_t rowBegin, uint32_t rowEnd, float *out) {
  if (rows % 16 || columns % 16) throw std::invalid_argument("an EXL3 tensor's sides must be whole 16x16 tiles");
  if (bits < 1 || bits > (half ? 3 : 8))
    throw std::invalid_argument("an EXL3 tensor's bits must be 1 to 8, or 1 to 3 with a half bit");
  if (rowBegin % 16 || rowEnd % 16 || rowEnd > rows || rowBegin > rowEnd)
    throw std::invalid_argument("an EXL3 row range must be whole 16x16 tiles inside the tensor");
  const uint32_t columnTiles = columns / 16, rowTiles = rows / 16;
  const uint32_t tileWords = half ? 16 * bits + 8 : 16 * bits;  // uint16 per tile; a half adds 8
  const uint16_t *slab = reinterpret_cast<const uint16_t *>(trellis);

  const std::vector<uint32_t> &perm = tensorCorePerm();
  std::vector<uint16_t> states(256);
  std::vector<float> tile(256);

  for (uint32_t kt = 0; kt < columnTiles; ++kt) {
    for (uint32_t nt = rowBegin / 16; nt < rowEnd / 16; ++nt) {
      const uint16_t *words = slab + (size_t(kt) * rowTiles + nt) * tileWords;
      if (half) unpackTileHalf(words, bits, states.data());
      else unpackTile(words, bits, states.data());
      for (uint32_t p = 0; p < 256; ++p) tile[perm[p]] = decodeMul1(states[p]);
      // A tile's own first index runs along the tensor's COLUMNS and its second
      // along its ROWS, the reverse of how the slab is ordered: the slab's
      // [K/16, N/16] says which tile, and inside a tile the trellis's row is K.
      for (uint32_t a = 0; a < 16; ++a)
        for (uint32_t b = 0; b < 16; ++b)
          out[(size_t(nt * 16 + b - rowBegin)) * columns + kt * 16 + a] = tile[a * 16 + b];
    }
  }
}

[[nodiscard]] inline std::vector<float> decodeRotated(const int16_t *trellis, uint32_t rows, uint32_t columns,
                                                      uint32_t bits, bool half = false) {
  std::vector<float> out(size_t(rows) * columns, 0.0f);
  decodeRotatedRows(trellis, rows, columns, bits, half, 0, rows, out.data());
  return out;
}

// The original-basis weights of a tensor: its rotated matrix, both sides
// rotated per 128x128 tile, then the two scale vectors applied.
//
// `rotated` is decodeRotated's output, [rows, columns]. suh runs along columns
// (K) and svh along rows (N).
// Rotates and scales a matrix in place: each 128x128 tile on both sides by
// H128/sqrt(128), then the row's own scale and each column's. `svhAt` is the
// scale of `out`'s first row, so a strip of a tensor's rows passes its own
// offset rather than the tensor's whole scale vector.
inline void reconstructRows(float *out, uint32_t rows, uint32_t columns, const float *suh, const float *svhAt) {
  if (rows % 128 || columns % 128)
    throw std::invalid_argument("EXL3's Hadamard tiles are 128x128, so both sides must be whole tiles");
  for (uint32_t rowBlock = 0; rowBlock < rows; rowBlock += 128) {
    for (uint32_t colBlock = 0; colBlock < columns; colBlock += 128) {
      float *tile = out + (size_t(rowBlock + 0)) * columns + colBlock;
      rotateTile128(tile, columns);
      // Both sides were rotated, so the tile carries r_scale squared, and each
      // row carries its own scale.
      for (uint32_t r = 0; r < 128; ++r) {
        float *row = tile + (size_t)r * columns;
        const float scale = svhAt[rowBlock + r] * kTileScale;
        for (uint32_t c = 0; c < 128; ++c) row[c] *= scale;
      }
    }
  }
  for (uint32_t r = 0; r < rows; ++r) {
    float *row = out + (size_t)r * columns;
    for (uint32_t c = 0; c < columns; ++c) row[c] *= suh[c];
  }
}

[[nodiscard]] inline std::vector<float> reconstruct(const std::vector<float> &rotated, uint32_t rows,
                                                    uint32_t columns, const float *suh, const float *svh) {
  if (rotated.size() != size_t(rows) * columns) throw std::invalid_argument("the rotated matrix's size is wrong");
  std::vector<float> out = rotated;
  reconstructRows(out.data(), rows, columns, suh, svh);
  return out;
}

// A tensor's weights, trellis and both scales in, original basis out. The
// scales are the checkpoint's float16 bits, not widened floats: this widens
// them, and a caller that pre-widened them would have its values read as bit
// patterns.
[[nodiscard]] inline std::vector<float> decodeTensor(const int16_t *trellis, uint32_t rows, uint32_t columns,
                                                     uint32_t bits, const uint16_t *suh, const uint16_t *svh,
                                                     bool half = false) {
  const std::vector<float> rotated = decodeRotated(trellis, rows, columns, bits, half);
  std::vector<float> suhWide(columns), svhWide(rows);
  for (uint32_t i = 0; i < columns; ++i) suhWide[i] = fromHalf(suh[i]);
  for (uint32_t i = 0; i < rows; ++i) svhWide[i] = fromHalf(svh[i]);
  return reconstruct(rotated, rows, columns, suhWide.data(), svhWide.data());
}

// ---------------------------------------------------------------------------
// the token table's rings (ngram_codec.py)
// ---------------------------------------------------------------------------

// Words one ring takes: `rowDim` positions at `bits` bits each, packed into
// uint16 words, plus the ring's own float16 scale in its first word. This is
// ExLlamaV3's ngram_codec.words_per_row, and it is why a ring's width cannot be
// read back from its word count alone: 65 words is 128 positions at 8 bits or
// 256 at 4. Both of this checkpoint's tables are recorded in the ngram file's
// __metadata__ (row_dim 128, K 8), which SafetensorsCheckpoint does not expose.
[[nodiscard]] inline constexpr uint64_t ngramWordsPerRow(uint32_t rowDim, uint32_t bits) noexcept {
  return 1 + uint64_t(rowDim) * bits / 16;
}

// Which hash head a table's global row belongs to, and its row within that head.
//
// Pure, and worth being so: this is where a trellis n-gram table can go wrong with
// no shape disagreeing. head_offsets and head_vocab_sizes are separate tensors
// whose lengths need not match the table's row count, and an off-by-one at a
// boundary -- or one head's bias standing in for a neighbour's -- decodes every
// affected row into a plausible number rather than an error. Shards split at a
// fixed row count (1250028 for Qwen4-35B-A3B) that does not align with head
// sizes, so a head straddles two shards: this takes the GLOBAL row and never a
// shard-local one.
//
// False when the row falls in no head's range. That is a checkpoint that does not
// describe its own table, not a row to clamp into the nearest head: clamping would
// serve one head's bias for another's across the whole tail.
struct NgramHead final {
  uint32_t head;
  uint64_t localRow;
};

[[nodiscard]] inline bool ngramHeadFor(const std::uint64_t *offsets, const std::uint64_t *vocabSizes,
                                       std::uint32_t heads, std::uint64_t globalRow, NgramHead &out) noexcept {
  for (std::uint32_t head = 0; head < heads; ++head) {
    const std::uint64_t start = offsets[head];
    const std::uint64_t size = vocabSizes[head];
    // Compared as globalRow - start < size rather than globalRow < start + size so
    // a checkpoint claiming more rows than uint64_t holds cannot wrap; the >= above
    // makes the subtraction safe.
    if (globalRow >= start && globalRow - start < size) {
      out = NgramHead{head, globalRow - start};
      return true;
    }
  }
  return false;
}

// One row of a trellis-quantized n-gram table: row[i] = codebook[state_i] * scale
// + bias[i].
//
// NOT the token table's decode. That one rotates each ring of 256 by H256/sqrt(256)
// and multiplies by a table of signs; this one does neither. ExLlamaV3's
// ngram_codec.dequant_rows is codebook[states] * scale plus a per-row bias, and
// the difference is not academic -- decoding a Qwen4-35B-A3B PLE row with the
// token table's decoder would produce a table that loads without complaint and
// retrieves the wrong embeddings. Checked against an independent quantization of
// the same model: +0.9893 without the bias, +0.9966 with head_bias[0] added back,
// which is what "subtract the head's bias before quantizing, add it after" means.
//
// `bias` is the row's own bias, already gathered for whichever hash head the row
// belongs to, or null for none. A row is one ring, so it decodes on its own.
inline void decodeNgramRow(const uint16_t *row, uint32_t rowDim, uint32_t bits, const float *bias, float *out) {
  if (rowDim < 16 || rowDim % 16) throw std::invalid_argument("an n-gram ring is a whole number of 16 positions");
  if (bits < 1 || bits > 8) throw std::invalid_argument("an n-gram ring's bits must be 1 to 8");
  const uint32_t streamBits = rowDim * bits;
  const uint32_t ringWords = uint32_t(streamBits / 16);

  // The ring is tail-biting: position i's 16-bit state is the 16 stream bits
  // ending at bit (i+1)*bits - 1, taken modulo the ring, so position i's bit m
  // lives at stream bit ((i - m/bits) mod rowDim)*bits + m%bits. That wrap is the
  // whole difference from a plain bitstring, and getting it wrong would decode
  // every row but the first plausibly.
  std::vector<uint32_t> stream(ringWords * 16);
  for (uint32_t w = 0; w < ringWords; ++w)
    for (uint32_t b = 0; b < 16; ++b) stream[w * 16 + b] = (row[1 + w] >> b) & 1u;

  const float scale = fromHalf(row[0]);
  std::vector<float> values(rowDim);
  for (uint32_t i = 0; i < rowDim; ++i) {
    uint32_t state = 0;
    for (uint32_t m = 0; m < 16; ++m) {
      const uint32_t at = ((i + rowDim - m / bits) % rowDim) * bits + m % bits;
      state |= stream[at] << m;
    }
    values[i] = decodeMul1(uint16_t(state)) * scale;
    if (bias) values[i] += bias[i];
  }
  for (uint32_t i = 0; i < rowDim; ++i) out[i] = values[i];
}

// One row of a trellis-quantized token table.
//
// ngram_codec's ring, at this checkpoint's row width of 256 and K of 6: a row
// is `rings` rings of 256 positions, each ring 1 + 16*K uint16 words with the
// ring's float16 scale in word 0. A position's 16-bit state is the ring's bits
// ending at bit (i+1)*K - 1, taken mod the ring's 256*K -- tail-biting, which
// is why the index wraps. Each decoded value is scaled by the ring's scale,
// the ring is rotated by H256/sqrt(256), and the table of signs multiplies it.
//
// `row` is one vocabulary row's words, [rings * (1 + 16*K)]. signs is
// [rings, 256]. out takes 256*rings values.
inline void decodeEmbedRow(const uint16_t *row, uint32_t rings, const float *signs, float *out) {
  constexpr uint32_t kRingDim = 256, kBits = 6;
  constexpr uint32_t kWordsPerRing = 1 + kRingDim * kBits / 16;  // 97
  uint16_t words[kRingDim * kBits / 16];
  uint32_t stream[kRingDim * kBits];
  uint16_t states[kRingDim];
  float values[kRingDim];

  for (uint32_t g = 0; g < rings; ++g) {
    const uint16_t *ring = row + size_t(g) * kWordsPerRing;
    const float scale = fromHalf(ring[0]);
    for (uint32_t w = 0; w < kRingDim * kBits / 16; ++w) words[w] = ring[1 + w];
    for (uint32_t w = 0; w < kRingDim * kBits / 16; ++w)
      for (uint32_t b = 0; b < 16; ++b) stream[w * 16 + b] = (words[w] >> b) & 1u;

    for (uint32_t i = 0; i < kRingDim; ++i) {
      uint32_t state = 0;
      for (uint32_t m = 0; m < 16; ++m) {
        const uint32_t source = ((i + kRingDim - m / kBits) % kRingDim) * kBits + m % kBits;
        state |= stream[source] << m;
      }
      states[i] = uint16_t(state);
      values[i] = decodeMul1(states[i]) * scale;
    }
    hadamardInPlace(values, kRingDim);
    const float rotation = 1.0f / 16.0f;  // sqrt(256)
    for (uint32_t i = 0; i < kRingDim; ++i) out[size_t(g) * kRingDim + i] = values[i] * rotation * signs[size_t(g) * kRingDim + i];
  }
}

} // namespace splash::model::exl3