#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <functional>
namespace acemusic {
using StageProgress = std::function<void(const char*, uint32_t, uint32_t)>;
enum class FlowOpening { frames_256, frames_768 };
std::vector<float> render_flow(const std::string& model, std::vector<float> text,
                               const std::vector<float>& music, uint64_t seed, int steps,
                               bool ab3, const std::vector<float>& prefix = {},
                               const StageProgress& progress = {}, FlowOpening opening = FlowOpening::frames_768,
                               const StageProgress& evaluation_progress = {});
// Planar stereo at 48 kHz, before any output gain. Peaks may exceed full scale: restore a
// source opening first, then call normalize_peak (restore.h) once over the finished take.
std::vector<float> decode_pcm(const std::string& model, const std::vector<float>& data,
                              const StageProgress& progress = {});
}
