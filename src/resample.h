#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace acemusic {
// `zeros` is the filter's half-width in zero crossings. The default matches the music
// tokenizer's reference; a wider filter keeps more of the top octave.
inline std::vector<float> resample_audio(const std::vector<float>& source, int from, int to, int zeros = 6) {
    if (from == to) return source;
    const int gcd = std::gcd(from, to);
    from /= gcd;
    to /= gcd;
    const double base = .99 * std::min(from, to);
    const int width = static_cast<int>(std::ceil(zeros * from / base));
    const int taps = 2 * width + from;
    if (static_cast<int64_t>(to) * taps > 20000000)
        throw std::runtime_error("unsupported sample-rate ratio");
    std::vector<float> kernels(static_cast<size_t>(to) * taps);
    const double pi = std::acos(-1.);
    for (int phase = 0; phase < to; ++phase) {
        for (int j = 0; j < taps; ++j) {
            const double t = std::clamp(((j - width) / double(from) - phase / double(to)) * base, -double(zeros), double(zeros));
            const double x = pi * t;
            const double window = std::cos(x / (2 * zeros));
            kernels[static_cast<size_t>(phase) * taps + j] = static_cast<float>(
                window * window * (x == 0 ? 1 : std::sin(x) / x) * base / from);
        }
    }
    const size_t count = (source.size() * to + from - 1) / from;
    std::vector<float> result(count);
    for (size_t i = 0; i < count; ++i) {
        const int64_t initial = static_cast<int64_t>(i / to) * from - width;
        const float* filter = kernels.data() + (i % to) * taps;
        float sum = 0;
        for (int j = 0; j < taps; ++j) {
            const int64_t index = initial + j;
            if (index >= 0 && static_cast<size_t>(index) < source.size()) sum += source[index] * filter[j];
        }
        result[i] = sum;
    }
    return result;
}

} // namespace acemusic
