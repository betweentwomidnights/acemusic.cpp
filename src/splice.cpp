#include "wav.h"
#include "resample.h"
#include "restore.h"
#include <iostream>
#include <limits>

namespace {
int frames_for_ms(const char* value, int rate, int limit) {
    std::size_t end;
    const double frames = std::stod(value, &end) * rate / 1000;
    if (value[end] || !std::isfinite(frames) || frames < 0 || frames > limit)
        throw std::runtime_error("time in milliseconds outside WAV bounds");
    return static_cast<int>(std::lround(frames));
}

int restore(const char* source_path, const char* render_path, const char* output,
            const char* fade_ms, const char* end_ms, bool gain_match) {
    int source_frames, source_channels, source_rate, frames, channels, rate;
    const auto source = acemusic::read_wav_planar(source_path, source_frames, source_channels, source_rate);
    auto render = acemusic::read_wav_planar(render_path, frames, channels, rate);
    if (source_channels > 2 || channels > 2)
        throw std::runtime_error("expected mono or stereo WAVs");
    const int end = frames_for_ms(end_ms, rate, frames - 1);
    if (!end) throw std::runtime_error("invalid restored source duration");
    acemusic::RestoreParams params;
    params.crossfade_seconds = frames_for_ms(fade_ms, rate, frames) / double(rate);
    params.gain_match = gain_match;
    acemusic::restore_source(render, frames, channels, rate, source.data(), source_frames,
                             source_channels, source_rate, end, params);
    acemusic::normalize_peak(render, "splice");
    acemusic::write_wav_planar(output, render.data(), frames, channels, rate);
    return 0;
}
}

int main(int argc, char** argv) try {
    if (argc >= 2 && std::string(argv[1]) == "--restore") {
        const bool gain_match = !(argc == 8 && std::string(argv[7]) == "--no-gain-match");
        if (argc != 7 && gain_match)
            throw std::runtime_error("usage: acemusic-splice --restore source.wav render.wav output.wav fade-ms prefix-end-ms [--no-gain-match]");
        return restore(argv[2], argv[3], argv[4], argv[5], argv[6], gain_match);
    }
    if (argc != 5 && argc != 6)
        throw std::runtime_error("usage: acemusic-splice source.wav extension.wav output.wav fade-ms [source-end-ms]");
    int source_frames, source_channels, source_rate, tail_frames, tail_channels, rate;
    auto source = acemusic::read_wav_planar(argv[1], source_frames, source_channels, source_rate);
    auto tail = acemusic::read_wav_planar(argv[2], tail_frames, tail_channels, rate);
    if (source_channels > 2 || tail_channels > 2)
        throw std::runtime_error("expected mono or stereo WAVs");
    const int source_end = argc == 6 ? frames_for_ms(argv[5], source_rate, source_frames) : source_frames;
    const auto resampled = std::llround(static_cast<double>(source_end) * rate / source_rate);
    if (resampled <= 0 || resampled + tail_frames > std::numeric_limits<int>::max() / 4)
        throw std::runtime_error("invalid output length");
    const int prefix = static_cast<int>(resampled);
    const int fade = frames_for_ms(argv[4], rate, std::min(prefix, tail_frames));
    const int join = prefix - fade;
    const int count = join + tail_frames;
    const int channels = std::max(source_channels, tail_channels);
    std::vector<float> out(static_cast<std::size_t>(count) * channels);
    for (int channel = 0; channel < channels; ++channel) {
        const auto* src = source.data() + static_cast<std::size_t>(channel % source_channels) * source_frames;
        const auto* next = tail.data() + static_cast<std::size_t>(channel % tail_channels) * tail_frames;
        auto* dst = out.data() + static_cast<std::size_t>(channel) * count;
        for (int i = 0; i < prefix; ++i) {
            const double pos = static_cast<double>(i) * source_rate / rate;
            const int left = std::min(static_cast<int>(pos), source_end - 1);
            const int right = std::min(left + 1, source_end - 1);
            dst[i] = src[left] + static_cast<float>(pos - left) * (src[right] - src[left]);
        }
        for (int i = 0; i < fade; ++i) {
            const float x = static_cast<float>(i + 1) / (fade + 1);
            dst[join + i] = (1.f - x) * dst[join + i] + x * next[i];
        }
        std::copy(next + fade, next + tail_frames, dst + prefix);
    }
    acemusic::write_wav_planar(argv[3], out.data(), count, channels, rate);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
