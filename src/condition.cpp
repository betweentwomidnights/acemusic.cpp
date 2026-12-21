#include "flash_lm.h"
#include "job_progress.h"
#include <algorithm>
#include <cmath>
#include <fstream>

namespace {

bool write_condition(
    acemusic::FlashLM& towers, const std::vector<int32_t>& ids, acemusic::Output stage, const char* path
) {
    std::ofstream out(path, std::ios::binary);
    if (!out)
        throw std::runtime_error("cannot open condition output");
    for (size_t pos = 0; pos < ids.size(); pos += 128) {
        const int count = static_cast<int>(std::min<size_t>(128, ids.size() - pos));
        auto rows = towers.forward(ids.data() + pos, nullptr, count, stage);
        if (!std::all_of(rows.begin(), rows.end(), [](float value) { return std::isfinite(value); }))
            return false;
        out.write(reinterpret_cast<const char *>(rows.data()), rows.size() * sizeof(float));
    }
    out.close();
    if (!out)
        throw std::runtime_error("condition write failed");
    return true;
}

} // namespace

int main(int argc, char **argv) try {
    if (argc != 6 && argc != 8)
        throw std::runtime_error("ACE Music https://acemusic.ai\nusage: acemusic-condition dit.gguf prompt.i32 lyric.i32 prompt.f32 "
                                 "lyric.f32 [music.i32 music.f32]");
    acemusic::FlashLM towers(argv[1], 2048, true);
    using acemusic::Output;
    const Output output[] = {Output::Prompt, Output::Lyrics, Output::MusicEmbedding};
    const int limits[] = {512, 2048, 15000};
    const int stages = argc == 8 ? 3 : 2;
    const auto report = acemusic::job_progress_writer(std::filesystem::u8path(argv[4]).parent_path());
    for (int i = 0; i < stages; i++) {
        if (report) report("condition", i, stages);
        std::ifstream in(argv[i == 2 ? 6 : i + 2], std::ios::binary | std::ios::ate);
        int64_t bytes = in.tellg();
        if (bytes <= 0 || bytes % 4 || bytes > limits[i] * 4)
            throw std::runtime_error("invalid condition size");
        std::vector<int32_t> ids(bytes / 4);
        if (!in.seekg(0).read(reinterpret_cast<char *>(ids.data()), bytes))
            throw std::runtime_error("short token read");
        if (i == 1)
            towers.reset();
        const char* destination = argv[i == 2 ? 7 : i + 4];
        bool finite = write_condition(towers, ids, output[i], destination);
        if (!finite && output[i] == Output::Lyrics && !towers.on_cpu()) {
            // Restart from the first token, since the lyric tower carries state across batches.
            fprintf(stderr, "[condition] nonfinite lyric conditioning on the selected backend; retrying on CPU\n");
            acemusic::FlashLM cpu_towers(argv[1], 2048, true, "cpu");
            finite = write_condition(cpu_towers, ids, output[i], destination);
        }
        if (!finite)
            throw std::runtime_error("nonfinite condition");
    }
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
