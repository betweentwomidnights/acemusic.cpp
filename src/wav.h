// wav.h — minimal 16-bit PCM WAV writer.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace acemusic {

namespace wav_detail {

struct FileHandle {
    FILE* f = nullptr;
    ~FileHandle() { if (f) fclose(f); }
};

inline std::vector<int16_t> interleave_planar_i16(const float* data, int n_samples,
                                                  int n_ch, int channel_stride) {
    if (!data || n_samples < 0 || n_ch < 1 || channel_stride < n_samples)
        throw std::invalid_argument("invalid planar audio geometry");
    auto clip = [](float v) {
        v = v < -1.f ? -1.f : (v > 1.f ? 1.f : v);
        return (int16_t)(v * 32767.0f);
    };
    std::vector<int16_t> inter((size_t)n_samples * n_ch);
    for (int s = 0; s < n_samples; ++s)
        for (int c = 0; c < n_ch; ++c)
            inter[(size_t)s*n_ch + c] = clip(data[(size_t)c*channel_stride + s]);
    return inter;
}

} // namespace wav_detail

// Write interleaved 16-bit WAV from planar f32 channels whose source planes may be
// longer than the requested output. channel_stride is the distance between channel
// starts; this matters when cropping a decoded buffer without first repacking it.
inline void write_wav_planar_strided(const std::string& path, const float* data, int n_samples,
                                     int n_ch, int sample_rate, int channel_stride) {
    std::vector<int16_t> inter = wav_detail::interleave_planar_i16(
        data, n_samples, n_ch, channel_stride);

    const uint32_t data_bytes = (uint32_t)inter.size() * sizeof(int16_t);
    const uint32_t byte_rate  = sample_rate * n_ch * 2;
#ifdef _WIN32
    FILE* f = _wfopen(std::filesystem::u8path(path).c_str(), L"wb");
#else
    FILE* f = fopen(path.c_str(), "wb");
#endif
    if (!f) throw std::runtime_error("cannot open WAV");
    auto u32 = [&](uint32_t v){ fwrite(&v, 4, 1, f); };
    auto u16 = [&](uint16_t v){ fwrite(&v, 2, 1, f); };
    fwrite("RIFF", 1, 4, f); u32(36 + data_bytes); fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f); u32(16); u16(1); u16((uint16_t)n_ch);
    u32(sample_rate); u32(byte_rate); u16((uint16_t)(n_ch*2)); u16(16);
    fwrite("data", 1, 4, f); u32(data_bytes);
    fwrite(inter.data(), 1, data_bytes, f);
    bool failed = ferror(f) != 0;
    if (fclose(f) || failed) throw std::runtime_error("WAV write failed");
}

// Write a complete tightly-packed planar buffer.
inline void write_wav_planar(const std::string& path, const float* data, int n_samples,
                             int n_ch, int sample_rate) {
    write_wav_planar_strided(path, data, n_samples, n_ch, sample_rate, n_samples);
}
} // namespace acemusic
