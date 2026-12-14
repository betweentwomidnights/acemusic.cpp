#include "flash_lm.h"
#include <cmath>
#include <fstream>

int main(int argc, char **argv) try {
    if (argc != 6 && argc != 8)
        throw std::runtime_error("ACE Music https://acemusic.ai\nusage: acemusic-condition dit.gguf prompt.i32 lyric.i32 prompt.f32 "
                                 "lyric.f32 [music.i32 music.f32]");
    acemusic::FlashLM towers(argv[1], 2048, true);
    using acemusic::Output;
    const Output output[] = {Output::Prompt, Output::Lyrics, Output::MusicEmbedding};
    const int limits[] = {512, 2048, 15000};
    for (int i = 0; i < (argc == 8 ? 3 : 2); i++) {
        std::ifstream in(argv[i == 2 ? 6 : i + 2], std::ios::binary | std::ios::ate);
        int64_t bytes = in.tellg();
        if (bytes <= 0 || bytes % 4 || bytes > limits[i] * 4)
            throw std::runtime_error("invalid condition size");
        std::vector<int32_t> ids(bytes / 4);
        if (!in.seekg(0).read(reinterpret_cast<char *>(ids.data()), bytes))
            throw std::runtime_error("short token read");
        if (i == 1)
            towers.reset();
        std::ofstream out(argv[i == 2 ? 7 : i + 4], std::ios::binary);
        for (int pos = 0; pos < int(ids.size()); pos += 128) {
            int count = std::min(128, int(ids.size()) - pos);
            auto rows = towers.forward(ids.data() + pos, nullptr, count, output[i]);
            for (float v : rows)
                if (!std::isfinite(v))
                    throw std::runtime_error("nonfinite condition");
            out.write(reinterpret_cast<char *>(rows.data()), rows.size() * 4);
        }
        out.close();
        if (!out)
            throw std::runtime_error("condition write failed");
    }
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
