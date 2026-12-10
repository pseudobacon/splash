#pragma once

#include "model/WeightSource.hpp"

#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace splash::model {

// A checkpoint's safetensors index. Opening parses only its shards' headers;
// the images read tensor data in bounded slices, without loading the MLX
// runtime or allocating tensors. It reads no configuration: inspection checks
// the model's config.json, the target's quantization included
// (inspectModelRoot). Of headers alone (SourceContents::Headers), as the
// installer copies them before any download, its tensors' data need not lie
// in its files, and a plan reads none of their values (holdsValues).
class SafetensorsCheckpoint final {
public:
  explicit SafetensorsCheckpoint(const std::filesystem::path &directory,
                                 SourceContents contents = SourceContents::Files);
  ~SafetensorsCheckpoint();
  // Whether its files hold its tensors' values: the plan of a checkpoint of
  // headers alone takes what their values decide as a start would without
  // them, and the start that loads it reads them.
  [[nodiscard]] bool holdsValues() const noexcept;
  [[nodiscard]] const SourceTensor *find(std::string_view name) const noexcept;
  [[nodiscard]] const SourceTensor &require(std::string_view name) const;
  // The names of its tensors that start with prefix, in order.
  [[nodiscard]] std::vector<std::string> names(std::string_view prefix) const;
  // A file's __metadata__ block, empty if it has none. EXL3's ngram file records
  // its table's geometry here -- row_dim and K -- and neither can be recovered
  // from a tensor's shape: a trellis ring's width does not determine its word
  // count, so 65 words is as easily 256 positions at 4 bits as 128 at 8.
  [[nodiscard]] std::map<std::string, std::string, std::less<>> metadata() const;
  void checkUnchanged() const;
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace splash::model
