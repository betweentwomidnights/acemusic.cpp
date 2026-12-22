#include "stage_process.h"
#include "audio_limits.h"
#include "resample.h"
#include "wav.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>

namespace fs = std::filesystem;

namespace {

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    if (!SetEnvironmentVariableA(name, value))
#else
    if (setenv(name, value, 1) != 0)
#endif
        throw std::runtime_error(std::string("cannot set ") + name);
}

// Writes the clip as interleaved 48 kHz stereo floats, cut to whole 40 ms frames.
size_t write_pcm(const std::string& wav, float gain_db, const fs::path& path) {
    int count, channels, rate;
    const auto planar = acemusic::read_wav_planar(wav, count, channels, rate, false);
    if (channels > 2 || count / double(rate) > acemusic::max_source_seconds + .04)
        throw std::runtime_error("expected a mono/stereo prefix of up to " +
                                 std::to_string(acemusic::max_source_seconds) + " seconds");
    std::vector<std::vector<float>> planes;
    for (int channel = 0; channel < channels; ++channel) {
        const auto* plane = planar.data() + static_cast<size_t>(channel) * count;
        planes.push_back(acemusic::resample_audio({plane, plane + count}, rate, 48000, 32));
    }
    const size_t frames = std::min(planes[0].size() / 1920, size_t(acemusic::max_source_seconds) * 25);
    if (frames < 1) throw std::runtime_error("prefix must be at least 40 ms");
    const float gain = std::pow(10.f, gain_db / 20);
    std::vector<float> pcm(frames * 1920 * 2);
    for (size_t i = 0; i < pcm.size(); ++i) pcm[i] = planes[i % 2 % channels][i / 2] * gain;
    std::ofstream out(path, std::ios::binary);
    if (!out.write(reinterpret_cast<const char*>(pcm.data()), pcm.size() * sizeof(float)))
        throw std::runtime_error("cannot write the source PCM");
    return frames;
}

int encode(const std::vector<std::string>& args) {
    const char* usage =
        "usage: acemusic-encode-latents WAV --out DIR --vae-encoder EXE --vae MODEL\n"
        "       --translator MODEL [--bin DIR] [--gain-db DB]\n"
        "       [--vae-device DEVICE] [--vae-threads N]\n";
    const std::set<std::string> flags{
        "--out", "--vae-encoder", "--vae", "--translator", "--bin",
        "--gain-db", "--vae-device", "--vae-threads"
    };
    std::map<std::string, std::string> options;
    std::string audio;
    for (size_t i = 1; i < args.size(); ++i) {
        const auto& arg = args[i];
        if (arg == "--help" || arg == "-h") {
            std::cout << usage;
            return 0;
        }
        if (flags.count(arg)) {
            if (++i == args.size() || !options.emplace(arg, args[i]).second)
                throw std::runtime_error("missing or repeated option: " + arg);
        } else if (arg.empty() || arg[0] == '-' || !audio.empty()) {
            throw std::runtime_error("unexpected argument: " + arg);
        } else {
            audio = arg;
        }
    }
    if (audio.empty()) throw std::runtime_error(usage);
    for (const auto* flag : {"--out", "--vae-encoder", "--vae", "--translator"})
        if (options[flag].empty()) throw std::runtime_error(std::string("required option: ") + flag);

    options.try_emplace("--gain-db", "-3");
    options.try_emplace("--vae-device", "cpu");
    options.try_emplace("--vae-threads", "4");
    options.try_emplace("--bin", fs::absolute(fs::u8path(args.front())).parent_path().u8string());
    size_t used;
    const auto gain = std::stof(options.at("--gain-db"), &used);
    if (!std::isfinite(gain) || used != options.at("--gain-db").size())
        throw std::runtime_error("gain must be finite");
    const int threads = std::stoi(options.at("--vae-threads"), &used);
    if (threads < 1 || threads > 256 || used != options.at("--vae-threads").size())
        throw std::runtime_error("VAE thread count must be between 1 and 256");

    const auto out = fs::u8path(options.at("--out"));
    if (out.has_parent_path()) fs::create_directories(out.parent_path());
    if (!fs::create_directory(out)) throw std::runtime_error("expected fresh output directory");
    const auto pcm = out / "source.f32";
    const auto means = out / "yue2-means.f32";
    const auto output = out / "audio-prefix.f32";
    const auto frames = write_pcm(audio, gain, pcm);

    // Without --full the encoder works in overlapping windows, which holds its memory near
    // 1 GB at any length. A single pass takes about 6 GB for 48 seconds.
    // TF32 rounds the YuE2 VAE inputs away from the CPU reference.
    set_env("GGML_CUDA_TF32", "0");
    acemusic::run_process({options.at("--vae-encoder"), "--model", options.at("--vae"), "--pcm-f32",
         pcm.u8string(), "--channels", "2", "--device", options.at("--vae-device"),
         "--threads", std::to_string(threads), "--out", means.u8string()});
    if (fs::file_size(means) != frames * 64 * sizeof(float))
        throw std::runtime_error("unexpected VAE frame count");

    set_env("ACEMUSIC_DEVICE", "cpu");
    auto translator = fs::u8path(options.at("--bin")) / "acemusic-translate-latents";
#ifdef _WIN32
    translator += ".exe";
#endif
    acemusic::run_process({translator.u8string(), options.at("--translator"), means.u8string(), output.u8string()});
    if (fs::file_size(output) != frames * 128 * sizeof(float))
        throw std::runtime_error("unexpected Flash latent frame count");
    fs::remove(pcm);
    std::cout << frames << " frames: " << output.u8string() << '\n';
    return 0;
}

} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
#else
int main(int argc, char** argv) {
#endif
    try {
        std::vector<std::string> args;
        for (int i = 0; i < argc; ++i) args.push_back(fs::path(argv[i]).u8string());
        return encode(args);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
