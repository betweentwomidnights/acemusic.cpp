#include "acemusic/c_api_v1.h"
#include "flash_lm.h"
#include "render.h"
#include "restore.h"
#include "sample.h"
#include <random>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>

namespace {
struct Cancelled {};
std::mutex render_mutex;

void set_error(acemusic_error_v1* error, const char* message) {
    if (error && error->size >= sizeof(*error))
        std::snprintf(error->message, sizeof(error->message), "%s", message);
}

void ACEMUSIC_CALL init(acemusic_render_request_v1* request) {
    if (!request) return;
    *request = {};
    request->size = sizeof(*request);
    request->steps = 15;
    request->seed = 42;
    request->crossfade_seconds = 0.03f;
    request->gain_match = 1;
}

void ACEMUSIC_CALL free_audio(acemusic_audio_v1* audio) {
    if (audio) {
        delete[] audio->samples;
        delete audio;
    }
}

void validate_ids(const int32_t* ids, uint32_t count, uint32_t capacity, int32_t vocab) {
    if (!ids || !count || count > capacity ||
        std::any_of(ids, ids + count, [=](int32_t id) { return id < 0 || id >= vocab; }))
        throw std::invalid_argument("invalid token IDs or count");
}

int32_t ACEMUSIC_CALL render(const acemusic_render_request_v1* request, acemusic_audio_v1** out,
                             acemusic_error_v1* error) {
    if (out) *out = nullptr;
    set_error(error, "");
    try {
        if (!out || !request || request->size < ACEMUSIC_RENDER_REQUEST_V1_MIN_SIZE)
            throw std::invalid_argument("invalid render request");
        // Copy only what the caller's struct holds; older, shorter requests restore nothing.
        acemusic_render_request_v1 r{};
        std::memcpy(&r, request, std::min<size_t>(request->size, sizeof(r)));
        if (request->size < sizeof(r)) {
            r.source_samples = nullptr;
            r.crossfade_seconds = 0.03f;
            r.gain_match = 1;
        }
        if (!r.models_dir || !*r.models_dir || !r.steps || r.steps > 1000 ||
            r.prefix_frames >= r.music_count || (r.prefix_frames && !r.prefix_latents))
            throw std::invalid_argument("invalid model directory, solver steps or latent prefix");
        validate_ids(r.prompt_ids, r.prompt_count, 512, 248320);
        validate_ids(r.lyric_ids, r.lyric_count, 2048, 248320);
        validate_ids(r.music_ids, r.music_count, 15000, 32768);
        if (r.source_samples &&
            (!r.prefix_frames || !r.source_frames || r.source_frames > 48000ull * 600 ||
             r.source_channels < 1 || r.source_channels > 2 || r.source_rate < 8000 ||
             r.source_rate > 384000 || !std::isfinite(r.crossfade_seconds) ||
             r.crossfade_seconds < 0 || r.crossfade_seconds > 1 ||
             std::any_of(r.source_samples, r.source_samples + r.source_frames * r.source_channels,
                         [](float x) { return !std::isfinite(x); })))
            throw std::invalid_argument("invalid source restoration");
        acemusic::StageProgress progress = [&](const char* stage, uint32_t current, uint32_t total) {
            if (r.progress && r.progress(r.user, stage, current, total)) throw Cancelled{};
        };
        auto model_dir = std::filesystem::u8path(r.models_dir);
        auto dit = (model_dir / "dit.gguf").u8string();
        std::vector<float> text, music, prefix;
        if (r.prefix_frames) {
            prefix.assign(r.prefix_latents, r.prefix_latents + size_t(r.prefix_frames) * 128);
            if (std::any_of(prefix.begin(), prefix.end(), [](float x) { return !std::isfinite(x); }))
                throw std::invalid_argument("nonfinite latent prefix");
        }
        const std::lock_guard<std::mutex> lock(render_mutex);
        progress("condition", 0, 3);
        {
            using acemusic::Output;
            acemusic::FlashLM towers(dit.c_str(), 2048, true);
            auto project = [&](const int32_t* ids, uint32_t count, Output kind, std::vector<float>& result) {
                for (uint32_t pos = 0; pos < count; pos += 128) {
                    auto rows = towers.forward(ids + pos, nullptr, std::min(128u, count - pos), kind);
                    result.insert(result.end(), rows.begin(), rows.end());
                }
            };
            project(r.prompt_ids, r.prompt_count, Output::Prompt, text);
            progress("condition", 1, 3);
            towers.reset();
            project(r.lyric_ids, r.lyric_count, Output::Lyrics, text);
            progress("condition", 2, 3);
            project(r.music_ids, r.music_count, Output::MusicEmbedding, music);
        }
        auto latent = acemusic::render_flow(dit, std::move(text), music, r.seed, r.steps, true, prefix, progress);
        auto pcm = acemusic::decode_pcm((model_dir / "decoder.gguf").u8string(), latent, progress);
        const int frames = static_cast<int>(pcm.size() / 2);
        if (r.source_samples) {
            acemusic::RestoreParams params;
            params.crossfade_seconds = r.crossfade_seconds;
            params.gain_match = r.gain_match != 0;
            acemusic::restore_source(pcm, frames, 2, 48000, r.source_samples,
                                     static_cast<int>(r.source_frames), static_cast<int>(r.source_channels),
                                     static_cast<int>(r.source_rate),
                                     static_cast<long long>(r.prefix_frames) * 1920, params);
        }
        acemusic::normalize_peak(pcm, "decoder");
        auto audio = std::make_unique<acemusic_audio_v1>();
        auto samples = std::make_unique<float[]>(pcm.size());
        std::copy(pcm.begin(), pcm.end(), samples.get());
        *audio = {sizeof(acemusic_audio_v1), 48000, 2, 0, pcm.size() / 2, samples.release()};
        *out = audio.release();
        return ACEMUSIC_OK_V1;
    } catch (const Cancelled&) {
        set_error(error, "cancelled");
        return ACEMUSIC_CANCELLED_V1;
    } catch (const std::invalid_argument& ex) {
        set_error(error, ex.what());
        return ACEMUSIC_INVALID_ARGUMENT_V1;
    } catch (const std::exception& ex) {
        set_error(error, ex.what());
        return ACEMUSIC_RENDER_FAILED_V1;
    } catch (...) {
        set_error(error, "unknown render error");
        return ACEMUSIC_RENDER_FAILED_V1;
    }
}

void ACEMUSIC_CALL init_sample(acemusic_sample_request_v1* request) {
    if (!request) return;
    *request = {};
    request->size = sizeof(*request);
    request->seed = 42;
}

int32_t ACEMUSIC_CALL sample_music(const acemusic_sample_request_v1* request, int32_t* ids,
                                   uint32_t* count, acemusic_error_v1* error) {
    if (count) *count = 0;
    set_error(error, "");
    try {
        if (!ids || !count || !request || request->size < sizeof(*request))
            throw std::invalid_argument("invalid sampling request");
        const auto& r = *request;
        if (!r.models_dir || !*r.models_dir || !r.max_new_tokens || r.max_new_tokens > 15000)
            throw std::invalid_argument("invalid models directory or music token limit");
        validate_ids(r.prefix_ids, r.prefix_count, 32768 - r.max_new_tokens, acemusic::vocab_size);
        acemusic::StageProgress progress = [&](const char* stage, uint32_t current, uint32_t total) {
            if (r.progress && r.progress(r.user, stage, current, total)) throw Cancelled{};
        };
        const std::lock_guard<std::mutex> lock(render_mutex);
        progress("music", 0, r.max_new_tokens);
        auto path = (std::filesystem::u8path(r.models_dir) / "lm-int8.gguf").u8string();
        std::vector<float> noise;
        if (!r.loop_noise) {
            noise.resize(size_t(r.prefix_count + r.max_new_tokens) * 2048);
            std::mt19937 rng(42);
            std::normal_distribution<float> normal(0, 1.f / std::sqrt(2048.f));
            for (auto& value : noise) value = normal(rng);
        }
        const auto result = acemusic::sample_tokens(path.c_str(), "music", r.prefix_ids,
            r.loop_noise ? r.loop_noise : noise.data(), r.prefix_count, r.max_new_tokens,
            r.seed, 128, 1, progress);
        std::copy(result.ids.begin(), result.ids.end(), ids);
        *count = static_cast<uint32_t>(result.ids.size());
        return ACEMUSIC_OK_V1;
    } catch (const Cancelled&) {
        set_error(error, "cancelled");
        return ACEMUSIC_CANCELLED_V1;
    } catch (const std::invalid_argument& ex) {
        set_error(error, ex.what());
        return ACEMUSIC_INVALID_ARGUMENT_V1;
    } catch (const std::exception& ex) {
        set_error(error, ex.what());
        return ACEMUSIC_RENDER_FAILED_V1;
    } catch (...) {
        set_error(error, "unknown sampling error");
        return ACEMUSIC_RENDER_FAILED_V1;
    }
}

const acemusic_api_v1 api{sizeof(acemusic_api_v1), ACEMUSIC_ABI_VERSION_1, init, render, free_audio, init_sample, sample_music};
}

extern "C" ACEMUSIC_API const acemusic_api_v1* ACEMUSIC_CALL acemusic_get_api(uint32_t version) {
    return version == ACEMUSIC_ABI_VERSION_1 ? &api : nullptr;
}
