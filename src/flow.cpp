#include "flow.h"
#include "flow_solver.h"
#include <chrono>
#include <filesystem>
#include <fstream>

using namespace acemusic;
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
    if (argc != 7)
        throw std::runtime_error("ACE Music https://acemusic.ai\nusage: acemusic-flow dit.gguf run-dir latent.f32 seed steps ab3|euler");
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
    // Respect an explicit user override. TF32 rounding compounds across flow steps.
    if (!std::getenv("GGML_CUDA_TF32")) {
#ifdef _WIN32
        _putenv_s("GGML_CUDA_TF32", "0");
#else
        setenv("GGML_CUDA_TF32", "0", 0);
#endif
    }
    FlashFlow flow(argv[1]);
    auto start = std::chrono::steady_clock::now();
    int windows = 0;
    Floats result(total * 128);
    // First window establishes context. Each following window keeps 240
    // frames fixed, revisits the last 16, then generates up to 512 new ones.
    for (int done = 0; done < total;) {
        int overlap = std::min(done, 256);
        int begin = done - overlap;
        int end = std::min(total, done + (done ? 512 : 256));
        int redo = std::min(16, overlap), locked = overlap - redo;
        Floats codes(music.begin() + begin * 2048, music.begin() + end * 2048);
        flow.prepare(text, codes);
        auto noise = flow_noise(end - begin, seed);
        auto previous = result.begin() + begin * 128;
        auto predict = [&](Floats &x, float t) {
            // The solver never mixes positions. Overwrite locked rows at
            // every evaluation, including the initial midpoint prediction.
            for (int k = 0; k < locked * 128; k++)
                x[k] = (1 - t) * previous[k] + t * noise[k];
            return flow(x, t);
        };
        auto window = solve_flow(predict, noise, steps, solver == "ab3");
        for (int j = 0; j < redo; j++) {
            float alpha = float(j) / (redo - 1);
            for (int k = (locked + j) * 128; k < (locked + j + 1) * 128; k++)
                previous[k] += (window[k] - previous[k]) * alpha;
        }
        std::copy(window.begin() + overlap * 128, window.end(), result.begin() + done * 128);
        done = end;
        windows++;
    }
    double sum = 0;
    for (float x : result)
        sum += double(x) * x;
    if (!std::isfinite(sum))
        throw std::runtime_error("nonfinite output");
    fprintf(stderr, "[flow] %d evaluations, %.2f seconds, latent RMS %.5f\n",
            windows * (steps + (solver == "ab3")),
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
            std::sqrt(sum / result.size()));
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
