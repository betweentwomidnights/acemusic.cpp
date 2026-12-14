#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <functional>
namespace acemusic {
using StageProgress = std::function<void(const char*, uint32_t, uint32_t)>;
std::vector<float> render_flow(const std::string& model, std::vector<float> text,
                               const std::vector<float>& music, uint64_t seed, int steps,
                               bool ab3, const std::vector<float>& prefix = {},
                               const StageProgress& progress = {});
std::vector<float> decode_pcm(const std::string& model, const std::vector<float>& data,
                              const StageProgress& progress = {});
}
