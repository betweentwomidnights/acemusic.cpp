#pragma once
#include "render.h"
#include <memory>
namespace acemusic {
class FlashLM;
struct SampleResult {
    std::vector<int32_t> ids;
    std::vector<float> logits;
    bool ended_on_eos = false;
};
class SamplingSession {
  public:
    explicit SamplingSession(std::string path);
    ~SamplingSession();
    SampleResult sample(const std::string& stage, const int32_t* ids, const float* noise,
                        int size, int limit, uint32_t seed, int batch, float temperature,
                        const StageProgress& progress = {});
    void release();

  private:
    std::string path_;
    std::unique_ptr<FlashLM> lm_;
};

SampleResult sample_tokens(const char* path, const std::string& stage, const int32_t* ids,
                           const float* noise, int size, int limit, uint32_t seed, int batch,
                           float temperature, const StageProgress& progress = {});
}
