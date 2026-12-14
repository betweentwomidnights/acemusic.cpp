#pragma once
// Continuation source restoration, ported from sa3.cpp's splice_continuation_source.
//
// The decoder's opening is the community encoders' reconstruction of the source, so it carries
// their level and detail loss. Pasting the original samples back over that region removes the
// round trip from the audio the listener already knows.
//
// Splice BEFORE the output gain: the seam then gets the same peak normalization as the audio on
// either side of it. Splicing after the gain restores the source at unity while the render keeps
// its reduction, which leaves a level step at the join.
#include "resample.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace acemusic {

struct RestoreParams {
    double crossfade_seconds = 0.03; // equal-power crossfade ending at the restore point
    bool gain_match = true;          // RMS-match the restored source to the render's opening
};

struct RestoreResult {
    int end = 0;       // frames restored, at the render rate
    int crossfade = 0; // frames of crossfade inside [0, end)
    float gain = 1.f;  // gain applied to the restored source
};

// Restore `source` over [0, end) of `render`, crossfading into the render over its last
// `crossfade_seconds`. Both buffers are planar. A source with the render's channel count passes
// through, a mono source repeats, and anything else downmixes to mono first. The restored length
// is bounded by the source, so a caller may ask for more than it supplied.
inline RestoreResult restore_source(std::vector<float>& render, int frames, int channels, int rate,
                                    const float* source, int source_frames, int source_channels,
                                    int source_rate, long long end, const RestoreParams& params) {
    if (frames <= 0 || channels <= 0 || rate <= 0 ||
        render.size() < static_cast<size_t>(frames) * channels)
        throw std::invalid_argument("invalid render geometry");
    if (!source || source_frames <= 0 || source_channels <= 0 || source_rate <= 0)
        throw std::invalid_argument("invalid source audio");
    if (!std::isfinite(params.crossfade_seconds) || params.crossfade_seconds < 0 ||
        params.crossfade_seconds > 1)
        throw std::invalid_argument("crossfade must be between 0 and 1 second");

    std::vector<std::vector<float>> planes;
    if (source_channels == channels || source_channels == 1) {
        for (int c = 0; c < source_channels; ++c) {
            const float* plane = source + static_cast<size_t>(c) * source_frames;
            planes.push_back(resample_audio({plane, plane + source_frames}, source_rate, rate));
        }
    } else {
        std::vector<float> mono(source_frames);
        for (int s = 0; s < source_frames; ++s) {
            float sum = 0;
            for (int c = 0; c < source_channels; ++c) sum += source[static_cast<size_t>(c) * source_frames + s];
            mono[s] = sum / source_channels;
        }
        planes.push_back(resample_audio(mono, source_rate, rate));
    }
    const auto& plane_for = [&](int c) -> const std::vector<float>& {
        return planes[planes.size() == 1 ? 0 : c];
    };

    end = std::min<long long>({end, static_cast<long long>(planes[0].size()), frames});
    if (end <= 0) throw std::invalid_argument("no source audio to restore");
    RestoreResult result;
    result.end = static_cast<int>(end);
    result.crossfade = static_cast<int>(std::min<long long>(std::llround(params.crossfade_seconds * rate), end / 2));
    const int hard_end = result.end - result.crossfade;

    if (params.gain_match) {
        double source_energy = 0, render_energy = 0;
        for (int c = 0; c < channels; ++c) {
            const auto& restored = plane_for(c);
            const float* out = render.data() + static_cast<size_t>(c) * frames;
            for (int s = 0; s < result.end; ++s) {
                source_energy += double(restored[s]) * restored[s];
                render_energy += double(out[s]) * out[s];
            }
        }
        const double count = double(channels) * result.end;
        const double source_rms = std::sqrt(source_energy / count);
        const double render_rms = std::sqrt(render_energy / count);
        // A silent side has no level to match; leave the source alone rather than divide by ~0.
        if (source_rms > 1e-6 && render_rms > 1e-6)
            result.gain = static_cast<float>(std::clamp(render_rms / source_rms, 0.25, 4.0));
    }

    const double half_pi = std::acos(-1.) / 2;
    for (int c = 0; c < channels; ++c) {
        const auto& restored = plane_for(c);
        float* out = render.data() + static_cast<size_t>(c) * frames;
        for (int s = 0; s < hard_end; ++s) out[s] = restored[s] * result.gain;
        // A one-frame crossfade at phase 0 would be pure source; keep the render's sample there.
        if (result.crossfade > 1) {
            for (int i = 0; i < result.crossfade; ++i) {
                const double phase = half_pi * i / (result.crossfade - 1);
                const int s = hard_end + i;
                out[s] = static_cast<float>(restored[s] * result.gain * std::cos(phase) +
                                            out[s] * std::sin(phase));
            }
        }
    }
    std::fprintf(stderr, "[restore] source to %.3f s, %.1f ms crossfade, gain %.4f\n",
                 double(result.end) / rate, 1000. * result.crossfade / rate, result.gain);
    return result;
}

// One shared gain for the whole take: bring a peak above full scale down to 0.98.
inline float normalize_peak(std::vector<float>& pcm, const char* label) {
    float peak = 0;
    for (float x : pcm) peak = std::max(peak, std::abs(x));
    if (peak <= 1.f) return 1.f;
    const float gain = 0.98f / peak;
    std::fprintf(stderr, "[%s] peak %.4f, stereo gain %.4f\n", label, peak, gain);
    for (float& x : pcm) x *= gain;
    return gain;
}

} // namespace acemusic
