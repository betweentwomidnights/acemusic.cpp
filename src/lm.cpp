#include "sample.h"
#include "job_progress.h"
#include <stdexcept>
#include <fstream>
#include <iostream>

int main(int argc, char **argv) try {
    using namespace acemusic;
    if (argc != 9 && argc != 10)
        throw std::runtime_error(
            "ACE Music https://acemusic.ai\nusage: acemusic-lm lm.gguf request.bin output.bin plan|music|abc count seed batch temperature [music-stop.txt]");
    std::string stage = argv[4];
    bool music = stage == "music";
    if (!music && stage != "plan" && stage != "abc")
        throw std::runtime_error("invalid stage");
    int limit = std::stoi(argv[5]), batch = std::stoi(argv[7]);
    auto seed = static_cast<uint32_t>(std::stoul(argv[6]));
    float temperature = std::stof(argv[8]);
    if (!(temperature >= 0 && temperature <= 10) || limit < 0 || limit > 15000 || batch < 1 ||
        batch > 512)
        throw std::runtime_error("invalid sampling parameters");
    if (argc == 10 && (!music || !limit))
        throw std::runtime_error("stop reporting requires music sampling");
    std::ifstream in(argv[2], std::ios::binary);
    int32_t size;
    if (!in.read(reinterpret_cast<char *>(&size), 4) || size < 1 || size > 32768 - limit)
        throw std::runtime_error("invalid prefix length");
    std::vector<int32_t> ids(size);
    std::vector<float> noise((size + limit) * 2048);
    if (!in.read(reinterpret_cast<char *>(ids.data()), size * 4) ||
        !in.read(reinterpret_cast<char *>(noise.data()), noise.size() * 4))
        throw std::runtime_error("truncated request");
    const auto report = job_progress_writer(std::filesystem::u8path(argv[3]).parent_path());
    StageProgress progress;
    if (report) {
        report(stage.c_str(), 0, 0);
        progress = [&](const char*, uint32_t step, uint32_t total) { report(stage.c_str(), step, total); };
    }
    auto result = sample_tokens(argv[1], stage, ids.data(), noise.data(), size, limit,
                                seed, batch, temperature, progress);
    std::ofstream out(argv[3], std::ios::binary);
    if (!out)
        throw std::runtime_error("cannot open LM output");
    if (!limit)
        out.write(reinterpret_cast<char *>(result.logits.data()), result.logits.size() * 4);
    else
        out.write(reinterpret_cast<char *>(result.ids.data()), result.ids.size() * 4);
    out.close();
    if (!out)
        throw std::runtime_error("cannot write LM output");
    if (argc == 10) {
        std::ofstream stop(std::filesystem::u8path(argv[9]));
        stop << (result.ended_on_eos ? "eos" : "limit");
        stop.close();
        if (!stop) throw std::runtime_error("cannot write LM stop reason");
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
