#include "flash_lm.h"
#include "sampling.h"
#include "sample.h"

acemusic::SampleResult acemusic::sample_tokens(
    const char* path, const std::string& stage, const int32_t* ids, const float* noise,
    int size, int limit, uint32_t seed, int batch, float temperature, const StageProgress& progress) {
    std::mt19937 rng(seed);
    Sampling cfg = stage == "music" ? Sampling{1, .95f, 1.2f, 100, 50}
                   : stage == "plan" ? Sampling{1, .9f, 1, 30, 0}
                                     : Sampling{.7f, .9f, 1.005f, 30, 100};
    cfg.temperature = temperature;
    FlashLM lm(path, size + limit);
    const bool music = stage == "music";
    auto head = music ? Output::MusicLogits : Output::TextLogits;
    std::vector<float> scores;
    for (int i = 0; i < size; i += batch) {
        int n = std::min(size - i, batch);
        scores =
            lm.forward(ids + i, noise + 2048 * i, n, i + n == size ? head : Output::Prefill);
    }
    if (!limit) return {{}, std::move(scores)};
    std::vector<int32_t> generated;
    std::vector<int> history;
    for (int i = 0; i < limit; i++) {
        if (progress && i % 25 == 0) progress("music", i, limit);
        if (!music)
            scores.resize(stage == "abc" ? 248044 : music_base);
        int32_t id = cfg.draw(std::move(scores), history, rng);
        if (music && id >= music_count)
            return {std::move(generated), {}, true};
        history.push_back(id);
        generated.push_back(id);
        if (!music && (id == 248044 || id == 248046 || (stage == "plan" && id == 248069)))
            break;
        if (stage == "abc" && history.size() >= 3 && history[history.size() - 3] == 510 &&
            history[history.size() - 2] == 13290 && id == 29)
            break;
        if (i + 1 == limit)
            break;
        if (music)
            id += music_base;
        scores = lm.forward(&id, noise + 2048 * (size + i), 1, head);
    }
    return {std::move(generated), {}};
}
