// Stress test: does the repo's real EXL3 codec decode this checkpoint's vision
// tower, and does it land on the same bytes the checkpoint's own BF16 tensors
// hold?
//
// Cosine alone cannot answer that: it is scale-invariant, so a decode that is
// right in direction and wrong in magnitude scores 1.0. What follows therefore
// reports, per tensor, the three things cosine hides:
//
//   bit-exact  how many of the tensor's values, rounded to bf16, equal the
//             checkpoint's own bf16 value for that position
//   scale     the ratio of the decoded RMS to the reference RMS
//   spread    the largest single absolute difference, and whether any value is
//             not finite
//
// Usage: exl3-vision-probe <checkpoint-dir>          the tower's decode
//        exl3-vision-probe <checkpoint-dir> image    the written image's content

#include "model/Exl3Codec.hpp"
#include "model/VisionLoader.hpp"
#include "model/VisionPreparation.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

using splash::model::exl3::decodeTensor;
using splash::model::exl3::fromHalf;

struct Entry {
  std::string dtype;
  std::vector<uint64_t> shape;
  uint64_t begin = 0, end = 0;
};

// A safetensors header. Each entry's value is itself an object, so the parser
// walks the nesting rather than assuming a bare string follows the key.
class Header final {
public:
  explicit Header(const std::string &json) { parse(json); }
  [[nodiscard]] const std::map<std::string, Entry> &entries() const noexcept { return entries_; }

private:
  void parse(const std::string &json) {
    size_t i = 0;
    const auto skip = [&] {
      while (i < json.size() && (json[i] == ' ' || json[i] == '\t' || json[i] == '\n' || json[i] == '\r')) ++i;
    };
    const auto string = [&] {
      skip();
      if (i >= json.size() || json[i] != '"') return std::string();
      const size_t s = ++i;
      while (i < json.size() && json[i] != '"') ++i;
      const std::string out = json.substr(s, i - s);
      ++i;
      return out;
    };
    const auto numbers = [&] {
      std::vector<uint64_t> out;
      while (i < json.size() && json[i] != ']') {
        if (isdigit(static_cast<unsigned char>(json[i]))) {
          const size_t s = i;
          while (i < json.size() && isdigit(static_cast<unsigned char>(json[i]))) ++i;
          out.push_back(std::stoull(json.substr(s, i - s)));
        } else {
          ++i;
        }
      }
      if (i < json.size()) ++i;  // the closing bracket, or the caller reads it as the next key
      return out;
    };
    skip();
    if (i < json.size() && json[i] == '{') ++i;
    while (true) {
      skip();
      if (i >= json.size() || json[i] == '}') break;
      const std::string name = string();
      if (name.empty()) break;
      skip();
      if (i < json.size() && json[i] == ':') ++i;
      Entry meta;
      skip();
      if (i < json.size() && json[i] == '{') ++i;
      while (true) {
        skip();
        if (i >= json.size() || json[i] == '}') break;
        const std::string key = string();
        if (key.empty()) break;
        skip();
        if (i < json.size() && json[i] == ':') ++i;
        skip();
        if (key == "dtype") {
          meta.dtype = string();
        } else if (key == "shape" || key == "data_offsets") {
          const auto values = numbers();
          if (key == "shape") {
            meta.shape = values;
          } else if (values.size() == 2) {
            meta.begin = values[0];
            meta.end = values[1];
          }
        } else if (i < json.size() && json[i] == '[') {
          while (i < json.size() && json[i] != ']') ++i;
          if (i < json.size()) ++i;
        } else if (i < json.size() && json[i] == '"') {
          string();
        }
        skip();
        if (i < json.size() && json[i] == ',') ++i;
      }
      if (i < json.size() && json[i] == '}') ++i;
      entries_[name] = meta;
      skip();
      if (i < json.size() && json[i] == ',') ++i;
      else break;
    }
  }
  std::map<std::string, Entry> entries_;
};

// A checkpoint directory: every shard it holds, and the tensors each names.
// Offsets are relative to the start of the shard's tensor data.
class Reader final {
public:
  explicit Reader(const std::string &directory) {
    for (const char *name : {"model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors",
                             "model-00003-of-00003.safetensors"}) {
      const std::string path = directory + "/" + name;
      std::ifstream in(path, std::ios::binary);
      if (!in) continue;
      uint8_t sizeBytes[8] = {};
      in.read(reinterpret_cast<char *>(sizeBytes), 8);
      uint64_t length = 0;
      for (int i = 7; i >= 0; --i) length = (length << 8) | sizeBytes[i];
      std::string header(static_cast<size_t>(length), '\0');
      in.read(header.data(), length);
      const Header parsed(header);
      for (const auto &[tensor, meta] : parsed.entries()) {
        shardOf_[tensor] = path;
        entries_[tensor] = meta;
      }
      files_.push_back({path, std::vector<uint8_t>(std::istreambuf_iterator<char>(in),
                                                   std::istreambuf_iterator<char>())});
    }
  }

  [[nodiscard]] bool has(const std::string &name) const { return entries_.count(name) != 0; }

  [[nodiscard]] size_t shards() const noexcept { return files_.size(); }
  [[nodiscard]] size_t count() const noexcept { return entries_.size(); }

  [[nodiscard]] uint64_t size(const std::string &name, size_t axis) const {
    const auto &shape = at(name).shape;
    return axis < shape.size() ? shape[axis] : 0;
  }

  // A tensor's values as floats. BF16 widens by shifting; F16 goes through the
  // codec's own fromHalf, so the probe reads the same bits the codec does.
  [[nodiscard]] std::vector<float> read(const std::string &name) const {
    const Entry &meta = at(name);
    const uint8_t *base = data(name).data() + meta.begin;
    const uint64_t count = (meta.end - meta.begin) / 2;
    std::vector<float> out;
    if (meta.dtype == "BF16" || meta.dtype == "F16") {
      out.resize(count);
      for (uint64_t i = 0; i < count; ++i) {
        const uint16_t bits = uint16_t(base[2 * i]) | (uint16_t(base[2 * i + 1]) << 8);
        if (meta.dtype == "F16") {
          out[i] = fromHalf(bits);
        } else {
          const uint32_t f32 = uint32_t(bits) << 16;
          float value;
          __builtin_memcpy(&value, &f32, 4);
          out[i] = value;
        }
      }
    } else if (meta.dtype == "I16") {
      out.resize(count);
      for (uint64_t i = 0; i < count; ++i)
        out[i] = float(int16_t(uint16_t(base[2 * i]) | (uint16_t(base[2 * i + 1]) << 8)));
    } else {
      throw std::runtime_error("unsupported dtype " + meta.dtype);
    }
    return out;
  }

  // A tensor's bytes, for the codec's typed pointers.
  [[nodiscard]] std::vector<uint8_t> bytes(const std::string &name) const {
    const Entry &meta = at(name);
    const uint8_t *base = data(name).data() + meta.begin;
    return std::vector<uint8_t>(base, base + (meta.end - meta.begin));
  }

private:
  const Entry &at(const std::string &name) const {
    const auto it = entries_.find(name);
    if (it == entries_.end()) throw std::runtime_error("no tensor " + name);
    return it->second;
  }
  const std::vector<uint8_t> &data(const std::string &name) const {
    const std::string &path = shardOf_.at(name);
    for (const auto &[p, bytes] : files_)
      if (p == path) return bytes;
    throw std::runtime_error("no data for " + path);
  }
  std::map<std::string, std::string> shardOf_;
  std::map<std::string, Entry> entries_;
  std::vector<std::pair<std::string, std::vector<uint8_t>>> files_;
};

// A float rounded to bf16, the way the image stores one.
float roundBfloat16(float value) {
  const uint32_t bits = [&] {
    uint32_t b;
    __builtin_memcpy(&b, &value, 4);
    return b;
  }();
  // Round to nearest even on the 16 bits being dropped.
  const uint32_t lsb = (bits >> 16) & 1u;
  const uint32_t rounded = bits + 0x7FFFu + lsb;
  const uint32_t out = rounded & 0xFFFF0000u;
  float value2;
  __builtin_memcpy(&value2, &out, 4);
  return value2;
}

struct Report {
  std::string label;
  uint64_t values = 0, exact = 0;
  double referenceRms = 0, decodedRms = 0, maxDiff = 0;
  bool finite = true;
};

Report compare(const std::string &label, const std::vector<float> &decoded, const std::vector<float> &reference) {
  Report r;
  r.label = label;
  r.values = reference.size();
  double refSq = 0, decSq = 0;
  for (size_t i = 0; i < reference.size(); ++i) {
    const float a = roundBfloat16(decoded[i]);
    const float b = reference[i];
    if (a == b) ++r.exact;
    const float d = std::fabs(a - b);
    if (d > r.maxDiff) r.maxDiff = d;
    if (!std::isfinite(a) || !std::isfinite(b)) r.finite = false;
    refSq += double(b) * b;
    decSq += double(a) * a;
  }
  r.referenceRms = r.values ? std::sqrt(refSq / r.values) : 0;
  r.decodedRms = r.values ? std::sqrt(decSq / r.values) : 0;
  return r;
}

double cosine(const std::vector<float> &a, const std::vector<float> &b) {
  double dot = 0, na = 0, nb = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += double(a[i]) * b[i];
    na += double(a[i]) * a[i];
    nb += double(b[i]) * b[i];
  }
  return na == 0 || nb == 0 ? 0 : dot / (std::sqrt(na) * std::sqrt(nb));
}

// A float's BF16 bits, rounded to nearest even as the image stores them.
// (The local roundBfloat16 above returns the rounded FLOAT, for compare's
// value-to-value check; an image section holds the BITS.)
uint16_t bfloat16Bits(float value) {
  const uint32_t bits = [&] {
    uint32_t b;
    __builtin_memcpy(&b, &value, 4);
    return b;
  }();
  const uint32_t lsb = (bits >> 16) & 1u;
  const uint32_t rounded = (bits + 0x7FFFu + lsb) & 0xFFFF0000u;
  return uint16_t(rounded >> 16);
}

// One trellis tensor's decode, the image mode's reference: the codec's own
// whole-tensor decode, whose primitives the writer's strip decode shares -- so
// a difference between the two is the writer's, not the codec's.
std::vector<float> decodeTrellis(const Reader &reader, const std::string &stem) {
  const auto trellis = reader.bytes(stem + ".trellis");
  const auto suh = reader.bytes(stem + ".suh");
  const auto svh = reader.bytes(stem + ".svh");
  const uint32_t columns = uint32_t(reader.size(stem + ".trellis", 0)) * 16;
  const uint32_t rows = uint32_t(reader.size(stem + ".trellis", 1)) * 16;
  const uint32_t bits = uint32_t(reader.size(stem + ".trellis", 2)) / 16;
  return decodeTensor(reinterpret_cast<const int16_t *>(trellis.data()), rows, columns, bits,
                      reinterpret_cast<const uint16_t *>(suh.data()),
                      reinterpret_cast<const uint16_t *>(svh.data()));
}

// The written image's content: every section against the checkpoint's own
// tensors. A dense section (the tower's norms, biases, patch embedding,
// position table and its attention's qkv) must equal the checkpoint's tensor
// bit for bit -- those values are exactly BF16, so the writer copies them. A
// trellis section must equal this file's own decode of it, rounded to BF16 as
// the writer rounds. Padded rows and columns must be zero, decoded values
// finite and non-degenerate, and two writes of the same plan identical.
int checkImage(const std::string &directory, const Reader &reader) {
  const auto layout = splash::ops::visionLayout(splash::ops::VisionTower::Qwen, 2048);
  splash::model::VisionLoader loader(directory, splash::model::VisionSource::Exl3, layout);
  const auto &plan = loader.imagePlan();
  // Written over nonzero memory, as an image's buffer may hold.
  std::vector<uint8_t> bytes(plan.bytes, 0xFF);
  splash::model::vision::writeVision(bytes, plan);
  std::vector<uint8_t> again(plan.bytes, 0xFF);
  splash::model::vision::writeVision(again, plan);
  if (bytes != again) {
    std::fprintf(stderr, "image: two writes of the same plan differ\n");
    return 1;
  }
  std::printf("image: %llu bytes, %zu sections, two writes identical\n\n", (unsigned long long)plan.bytes,
              plan.sections.size());

  const std::string mlxPrefix = "vision_tower.";
  const std::string prefix = "model.visual.";
  int failures = 0;
  uint64_t compared = 0, mismatched = 0, padded = 0;
  for (const auto &s : plan.sections) {
    const std::string name = prefix + s.mlx.substr(mlxPrefix.size());
    if (s.patch) {
      std::fprintf(stderr, "  %s: the patch embedding was reordered; this checkpoint's is in the image's order\n",
                   name.c_str());
      ++failures;
      continue;
    }
    const uint16_t *img = reinterpret_cast<const uint16_t *>(bytes.data() + s.offset);
    // The section's expected values, [s.rows][s.columns], as the image stores
    // them: the checkpoint's tensor for a dense section, this file's decode
    // rounded to BF16 for a trellis one.
    std::vector<uint16_t> expected;
    const bool dense = reader.has(name);
    if (dense) {
      const std::vector<float> values = reader.read(name);
      const uint64_t count = uint64_t(s.rows) * s.columns;
      if (values.size() < count) {
        std::fprintf(stderr, "  %s: the checkpoint holds %zu values, the section %llu\n", name.c_str(),
                     values.size(), (unsigned long long)count);
        ++failures;
        continue;
      }
      expected.resize(count);
      for (uint64_t i = 0; i < count; ++i) expected[i] = bfloat16Bits(values[i]);
    } else {
      const auto stem = name.substr(0, name.rfind('.'));
      const std::vector<float> decoded = decodeTrellis(reader, stem);
      const uint32_t decodedColumns = uint32_t(reader.size(stem + ".trellis", 0)) * 16;
      bool finite = true;
      double rms = 0;
      for (float v : decoded) {
        if (!std::isfinite(v)) finite = false;
        rms += double(v) * v;
      }
      if (!finite || rms == 0) {
        std::fprintf(stderr, "  %s: its decode is %s or degenerate (rms %g)\n", name.c_str(),
                     finite ? "degenerate" : "not finite", std::sqrt(rms / decoded.size()));
        ++failures;
        continue;
      }
      expected.resize(uint64_t(s.rows) * s.columns);
      for (uint32_t r = 0; r < s.rows; ++r)
        for (uint32_t c = 0; c < s.columns; ++c)
          expected[uint64_t(r) * s.columns + c] =
              bfloat16Bits(decoded[uint64_t(r) * decodedColumns + c]);
    }
    uint64_t bad = 0, firstBad = 0;
    for (uint32_t r = 0; r < s.rows; ++r)
      for (uint32_t c = 0; c < s.columns; ++c) {
        const uint64_t i = uint64_t(r) * s.columns + c;
        if (img[uint64_t(r) * s.storedColumns + c] != expected[i]) {
          if (bad == 0) firstBad = i;
          ++bad;
        }
      }
    // Padded columns of every written row, and the padded rows themselves.
    uint64_t padBad = 0;
    for (uint32_t r = 0; r < s.storedRows; ++r) {
      const uint32_t from = r < s.rows ? s.columns : 0;
      for (uint32_t c = from; c < s.storedColumns; ++c)
        if (img[uint64_t(r) * s.storedColumns + c] != 0) ++padBad;
    }
    const uint64_t values = uint64_t(s.rows) * s.columns;
    compared += values;
    mismatched += bad;
    padded += padBad;
    if (bad || padBad) {
      ++failures;
      std::printf("  %-46s %s: %llu of %llu values differ, %llu padding not zero%s\n", name.c_str(),
                  dense ? "dense  " : "trellis", (unsigned long long)bad, (unsigned long long)values,
                  (unsigned long long)padBad,
                  (bad ? (" (first at row " + std::to_string(firstBad / s.columns) + ", column " +
                          std::to_string(firstBad % s.columns) + ": image " +
                          std::to_string(img[uint64_t(firstBad / s.columns) * s.storedColumns + firstBad % s.columns]) +
                          ", expected " + std::to_string(expected[firstBad]) + ")")
                       : std::string())
                      .c_str());
    }
  }
  std::printf("\nimage: %llu values compared, %llu differ, %llu padding values not zero; %s\n",
              (unsigned long long)compared, (unsigned long long)mismatched, (unsigned long long)padded,
              failures ? "FAILURES" : "all sections agree");
  return failures;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <checkpoint-dir> [image]\n", argv[0]);
    return 2;
  }
  const Reader reader(argv[1]);
  if (argc >= 3 && std::string(argv[2]) == "image") return checkImage(argv[1], reader);
  std::printf("shards: %zu  tensors: %zu\n\n", reader.shards(), reader.count());

  int failures = 0;
  double worstCosine = 1, worstScaleError = 0;
  uint64_t totalExact = 0, totalValues = 0;

  const auto decode = [&](const std::string &stem) {
    const auto trellis = reader.bytes(stem + ".trellis");
    const auto suh = reader.bytes(stem + ".suh");
    const auto svh = reader.bytes(stem + ".svh");
    // The trellis's first axis is columns/16 and its second rows/16, as
    // Exl3Codec.hpp's slab order says; its third is 16*bits.
    const uint32_t columns = uint32_t(reader.size(stem + ".trellis", 0)) * 16;
    const uint32_t rows = uint32_t(reader.size(stem + ".trellis", 1)) * 16;
    const uint32_t bits = uint32_t(reader.size(stem + ".trellis", 2)) / 16;
    return decodeTensor(reinterpret_cast<const int16_t *>(trellis.data()), rows, columns, bits,
                        reinterpret_cast<const uint16_t *>(suh.data()),
                        reinterpret_cast<const uint16_t *>(svh.data()));
  };

  for (int block = 0; block < 27; ++block) {
    const std::string p = "model.visual.blocks." + std::to_string(block) + ".";
    // The qkv section the image holds: q, k and v decoded and concatenated.
    std::vector<float> decoded;
    for (const char *proj : {"q_proj", "k_proj", "v_proj"}) decoded = [&] {
      std::vector<float> w = decode(p + "attn." + proj);
      decoded.insert(decoded.end(), w.begin(), w.end());
      return decoded;
    }();
    const auto qkv = reader.read(p + "attn.qkv.weight");
    const Report r = compare("qkv", decoded, qkv);
    const double c = cosine(decoded, qkv);
    const double scale = r.referenceRms ? r.decodedRms / r.referenceRms : 0;
    worstCosine = worstCosine < c ? worstCosine : c;
    if (std::fabs(scale - 1) > worstScaleError) worstScaleError = std::fabs(scale - 1);
    totalExact += r.exact;
    totalValues += r.values;
    // A 6-bit quantization moves most values, so bit-exactness is not the test;
    // the scale and the cosine are. A decode that got the magnitude wrong, or a
    // non-finite value, fails here.
    const bool ok = std::fabs(scale - 1) < 1e-3 && c > 0.999 && r.finite;
    if (!ok) ++failures;
    if (block < 2 || block == 26)
      std::printf("block %-2d qkv  scale %.6f  bit-exact %.1f%%  max|diff| %.3e  cosine %.6f  %s\n", block,
                  scale, 100.0 * r.exact / r.values, r.maxDiff, c, ok ? "ok" : "FAIL");
  }

  std::printf("\nqkv: worst scale error %.2e; worst cosine %.6f; %.1f%% of values bit-exact\n", worstScaleError,
              worstCosine, 100.0 * totalExact / totalValues);
  std::printf("%s\n", failures ? "FAILURES" : "all blocks ok");
  return failures;
}