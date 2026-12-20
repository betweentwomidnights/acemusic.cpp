#include "render.h"
#include "job_progress.h"
#include <stdexcept>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <filesystem>
#include <fstream>

using namespace acemusic;
using Floats = std::vector<float>;
static Floats read_rows(const std::filesystem::path &path, int limit) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    int64_t bytes = file.tellg();
    if (bytes <= 0 || bytes % 8192 || bytes > limit * 8192)
        throw std::runtime_error("invalid or missing projected condition: " + path.string());
    Floats data(bytes / 4);
    if (!file.seekg(0).read(reinterpret_cast<char *>(data.data()), bytes))
        throw std::runtime_error("short condition read");
    return data;
}

int main(int argc, char **argv) try {
    if (argc != 7 && argc != 8)
        throw std::runtime_error("ACE Music https://acemusic.ai\nusage: acemusic-flow dit.gguf run-dir latent.f32 seed steps ab3|euler [prefix-latent.f32]");
    auto dir = std::filesystem::path(argv[2]);
    auto text = read_rows(dir / "prompt.f32", 512);
    auto lyric = read_rows(dir / "lyric.f32", 2048);
    text.insert(text.end(), lyric.begin(), lyric.end());
    auto music = read_rows(dir / "music.f32", 15000);
    auto seed = std::stoull(argv[4]);
    int steps = std::stoi(argv[5]);
    std::string solver = argv[6];
    if (solver != "ab3" && solver != "euler")
        throw std::runtime_error("unknown solver");
    const int total = int(music.size() / 2048);
    Floats prefix;
    if (argc == 8) {
        std::ifstream file(argv[7], std::ios::binary | std::ios::ate);
        const int64_t bytes = file.tellg();
        const int frame_bytes = 128 * sizeof(float);
        if (bytes <= 0 || bytes % frame_bytes || bytes / frame_bytes >= total)
            throw std::runtime_error("invalid latent prefix length");
        prefix.resize(bytes / sizeof(float));
        if (!file.seekg(0).read(reinterpret_cast<char*>(prefix.data()), bytes))
            throw std::runtime_error("short latent prefix read");
    }
    auto opening = FlowOpening::frames_768;
    if (prefix.empty()) {
        if (const auto *value = std::getenv("ACEMUSIC_DIT_OPENING_FRAMES")) {
            const std::string_view frames(value);
            if (frames == "256")
                opening = FlowOpening::frames_256;
            else if (frames != "768")
                throw std::runtime_error("ACEMUSIC_DIT_OPENING_FRAMES must be 256 or 768");
        }
    }
    auto result = render_flow(argv[1], std::move(text), music, seed, steps, solver == "ab3", prefix, {}, opening,
                              job_progress_writer(dir));
    std::ofstream out(argv[3], std::ios::binary);
    out.write(reinterpret_cast<const char *>(result.data()), result.size() * 4);
    out.close();
    if (!out)
        throw std::runtime_error("latent write failed");
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
