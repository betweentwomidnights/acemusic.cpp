#pragma once
#include "render.h"
namespace acemusic {
struct SampleResult {
    std::vector<int32_t> ids;
    std::vector<float> logits;
    bool ended_on_eos = false;
};
SampleResult sample_tokens(const char* path, const std::string& stage, const int32_t* ids,
                           const float* noise, int size, int limit, uint32_t seed, int batch,
                           float temperature, const StageProgress& progress = {});
}
