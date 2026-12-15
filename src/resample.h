#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace acemusic {
inline std::vector<float> resample_audio(const std::vector<float>& source, int from, int to) {
    if (from == to) return source;
    const int gcd = std::gcd(from, to);
    from /= gcd;
    to /= gcd;
    const double base = .99 * std::min(from, to);
    const int width = static_cast<int>(std::ceil(6 * from / base));
    const int taps = 2 * width + from;
    if (static_cast<int64_t>(to) * taps > 20000000)
        throw std::runtime_error("unsupported sample-rate ratio");
    std::vector<float> kernels(static_cast<size_t>(to) * taps);
    const double pi = std::acos(-1.);
    for (int phase = 0; phase < to; ++phase) {
        for (int j = 0; j < taps; ++j) {
            const double t = std::clamp(((j - width) / double(from) - phase / double(to)) * base, -6., 6.);
            const double x = pi * t;
            const double window = std::cos(x / 12);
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
