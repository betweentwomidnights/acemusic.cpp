#include "flash_lm.h"
#include "sampling.h"
#include <fstream>
#include <iostream>

int main(int argc, char **argv) try {
    using namespace acemusic;
    if (argc != 9)
        throw std::runtime_error(
            "ACE Music https://acemusic.ai\nusage: acemusic-lm lm.gguf request.bin output.bin plan|music|abc count seed batch temperature");
    std::string stage = argv[4];
    bool music = stage == "music";
    if (!music && stage != "plan" && stage != "abc")
        throw std::runtime_error("invalid stage");
    int limit = std::stoi(argv[5]), batch = std::stoi(argv[7]);
    std::mt19937 rng(static_cast<uint32_t>(std::stoul(argv[6])));
    Sampling cfg = music             ? Sampling{1, .95f, 1.2f, 100, 50}
                   : stage == "plan" ? Sampling{1, .9f, 1, 30, 0}
                                     : Sampling{.7f, .9f, 1.005f, 30, 100};
    cfg.temperature = std::stof(argv[8]);
    if (!(cfg.temperature >= 0 && cfg.temperature <= 10) || limit < 0 || limit > 15000 || batch < 1 ||
        batch > 512)
        throw std::runtime_error("invalid sampling parameters");
    std::ifstream in(argv[2], std::ios::binary);
    int32_t size;
    if (!in.read(reinterpret_cast<char *>(&size), 4) || size < 1 || size > 32768 - limit)
        throw std::runtime_error("invalid prefix length");
    std::vector<int32_t> ids(size);
    std::vector<float> noise((size + limit) * 2048);
    if (!in.read(reinterpret_cast<char *>(ids.data()), size * 4) ||
        !in.read(reinterpret_cast<char *>(noise.data()), noise.size() * 4))
        throw std::runtime_error("truncated request");
    FlashLM lm(argv[1], size + limit);
    auto head = music ? Output::MusicLogits : Output::TextLogits;
    std::vector<float> scores;
    for (int i = 0; i < size; i += batch) {
        int n = std::min(size - i, batch);
        scores =
            lm.forward(ids.data() + i, noise.data() + 2048 * i, n, i + n == size ? head : Output::Prefill);
    }
    std::ofstream out(argv[3], std::ios::binary);
    if (!out)
        throw std::runtime_error("cannot open LM output");
    if (!limit)
        out.write(reinterpret_cast<char *>(scores.data()), scores.size() * 4);
    std::vector<int> history;
    for (int i = 0; i < limit; i++) {
        if (!music)
            scores.resize(stage == "abc" ? 248044 : music_base);
        int32_t id = cfg.draw(std::move(scores), history, rng);
        if (music && id >= music_count)
            break;
        history.push_back(id);
        out.write(reinterpret_cast<char *>(&id), 4);
        if (!music && (id == 248044 || id == 248046 || (stage == "plan" && id == 248069)))
            break;
        if (stage == "abc" && history.size() >= 3 && history[history.size() - 3] == 510 &&
            history[history.size() - 2] == 13290 && id == 29)
            break;
        if (i + 1 == limit)
            break;
        if (music)
            id += music_base;
        scores = lm.forward(&id, noise.data() + 2048 * (size + i), 1, head);
    }
    out.close();
    if (!out)
        throw std::runtime_error("cannot write LM output");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
