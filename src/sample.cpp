#include "flash_lm.h"
#include "sampling.h"
#include "sample.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>

acemusic::SamplingSession::SamplingSession(std::string path) : path_(std::move(path)) {}
acemusic::SamplingSession::~SamplingSession() = default;

void acemusic::SamplingSession::release() { lm_.reset(); }

acemusic::SampleResult acemusic::SamplingSession::sample(
    const std::string& stage, const int32_t* ids, const float* noise,
    int size, int limit, uint32_t seed, int batch, float temperature, const StageProgress& progress) {
    std::mt19937 rng(seed);
    Sampling cfg = stage == "music" ? Sampling{1, .95f, 1.2f, 100, 50}
                   : stage == "plan" ? Sampling{1, .9f, 1, 30, 0}
                                     : Sampling{.7f, .9f, 1.005f, 30, 100};
    cfg.temperature = temperature;
    using Clock = std::chrono::steady_clock;
    const bool detail = std::getenv("ACEMUSIC_PROFILE_DETAIL") != nullptr;
    const bool profile = detail || std::getenv("ACEMUSIC_PROFILE") != nullptr;
    FlashLM::ForwardTiming timing;
    const auto start = Clock::now();
    const bool reused = lm_ != nullptr;
    if (reused)
        lm_->reset(size + limit);
    else
        lm_ = std::make_unique<FlashLM>(path_.c_str(), size + limit);
    const auto ready = Clock::now();
    const bool music = stage == "music";
    // Text sampling already excludes these suffix rows. Keep the full head for raw logits.
    const int text_rows = !music && limit ? (stage == "abc" ? 248044 : music_base) : 0;
    auto head = music ? Output::MusicLogits : Output::TextLogits;
    std::vector<float> scores;
    for (int i = 0; i < size; i += batch) {
        int n = std::min(size - i, batch);
        const bool last = i + n == size;
        scores = lm_->forward(ids + i, noise + 2048 * i, n, last ? head : Output::Prefill,
                              nullptr, last ? text_rows : 0);
    }
    if (!limit) return {{}, std::move(scores)};
    const auto prefilled = Clock::now();
    double draw_seconds = 0;
    std::vector<int32_t> generated;
    std::vector<int> history;
    for (int i = 0; i < limit; i++) {
        if (progress && i % 25 == 0) progress("music", i, limit);
        const auto draw_start = profile ? Clock::now() : Clock::time_point{};
        int32_t id = cfg.draw(std::move(scores), history, rng);
        if (profile) draw_seconds += std::chrono::duration<double>(Clock::now() - draw_start).count();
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
        scores = lm_->forward(&id, noise + 2048 * (size + i), 1, head, detail ? &timing : nullptr, text_rows, true);
    }
    const auto finished = Clock::now();
    if (detail)
        std::fprintf(stderr, "[lm detail] %s build %.3f s, alloc %.3f s, upload %.3f s, "
                             "submit %.3f s, wait %.3f s, read %.3f s, bytes %zu, graphs %zu\n",
                     stage.c_str(), timing.build, timing.allocate, timing.upload, timing.submit,
                     timing.wait, timing.read, timing.bytes, timing.graphs);
    if (profile) {
        const auto seconds = [](auto from, auto to) { return std::chrono::duration<double>(to - from).count(); };
        const auto decode = seconds(prefilled, finished);
        std::fprintf(stderr, "[lm] %s %s %.3f s, prefill %d tokens %.3f s, decode %zu tokens %.3f s (%.1f tok/s; draw %.3f s)\n",
                     stage.c_str(), reused ? "reset cache" : "load/cache", seconds(start, ready), size, seconds(ready, prefilled),
                     generated.size(), decode, decode > 0 ? generated.size() / decode : 0., draw_seconds);
    }
    return {std::move(generated), {}};
}

acemusic::SampleResult acemusic::sample_tokens(
    const char* path, const std::string& stage, const int32_t* ids, const float* noise,
    int size, int limit, uint32_t seed, int batch, float temperature, const StageProgress& progress) {
    SamplingSession session(path);
    return session.sample(stage, ids, noise, size, limit, seed, batch, temperature, progress);
}
