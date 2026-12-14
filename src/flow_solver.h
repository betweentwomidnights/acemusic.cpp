#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace acemusic {
// Threefry2x32-20 with the split counters of the 768-frame streaming recipe.
inline std::vector<float> flow_noise(int frames, uint64_t seed) {
    constexpr uint32_t half = 768 * 64;
    if (frames <= 0 || frames > 768)
        throw std::runtime_error("expected 1..768 frames");
    uint32_t hi = uint32_t(seed >> 32), lo = uint32_t(seed);
    uint32_t key[] = {hi, lo, hi ^ lo ^ 0x1bd11bda};
    int rotations[][4] = {{13, 15, 26, 6}, {17, 29, 16, 24}};
    std::vector<float> result(frames * 128);
    auto normal = [](uint32_t word) {
        float upper = std::nextafter(1.f, 0.f);
        float value = 2 * std::min(float(word) * 0x1p-32f, upper) - upper;
        // Invert erf without relying on a platform-specific erfinv.
        double a = -6, b = 6;
        for (int j = 0; j < 32; j++) {
            double mid = (a + b) / 2;
            if (std::erf(mid / std::sqrt(2.)) < value)
                a = mid;
            else
                b = mid;
        }
        return float((a + b) / 2);
    };
    for (uint32_t i = 0; i < std::min<size_t>(result.size(), half); i++) {
        uint32_t x = i + hi, y = i + half + lo;
        for (int j = 0; j < 5; j++) {
            for (int shift : rotations[j % 2]) {
                x += y;
                y = x ^ ((y << shift) | (y >> (32 - shift)));
            }
            x += key[(j + 1) % 3];
            y += key[(j + 2) % 3] + j + 1;
        }
        result[i] = normal(x);
        if (i + half < result.size())
            result[i + half] = normal(y);
    }
    return result;
}

// Flash uses shift 1.0, so the reverse-time grid has constant spacing.
template <class Predict>
std::vector<float> solve_flow(Predict &predict, std::vector<float> x, int steps, bool ab3) {
    if (steps < 1 || steps > 1000)
        throw std::runtime_error("invalid flow step count");
    float dt = 1.f / steps;
    std::vector<float> previous, older;
    for (int i = 0; i < steps; i++) {
        float t = float(steps - i) / steps;
        auto velocity = predict(x, t);
        if (ab3 && i == 0) {
            auto half = x;
            for (size_t j = 0; j < x.size(); j++)
                half[j] -= .5f * dt * velocity[j];
            auto mid = predict(half, t - .5f * dt);
            for (size_t j = 0; j < x.size(); j++)
                x[j] -= dt * mid[j];
        } else {
            for (size_t j = 0; j < x.size(); j++) {
                float slope = velocity[j];
                if (ab3 && i == 1)
                    slope = 1.5f * slope - .5f * previous[j];
                if (ab3 && i > 1)
                    slope = (23 * slope - 16 * previous[j] + 5 * older[j]) / 12;
                x[j] -= dt * slope;
            }
        }
        older = std::move(previous);
        previous = std::move(velocity);
    }
    return x;
}
} // namespace acemusic
