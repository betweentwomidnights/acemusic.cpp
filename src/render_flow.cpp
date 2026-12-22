#include "flow.h"
#include "flow_solver.h"
#include "render.h"
#include <chrono>
#include <cstdlib>
#include <optional>
#include <string_view>

std::vector<float> acemusic::render_flow(const std::string& model, Floats text,
                                       const Floats& music, uint64_t seed, int steps,
                                       bool ab3, const Floats& prefix,
                                       const StageProgress& progress, FlowOpening opening,
                                       const StageProgress& evaluation_progress) {
    if (steps < 1 || steps > 1000) throw std::runtime_error("invalid flow step count");
    const int total = static_cast<int>(music.size() / 2048);
    const auto *precision = std::getenv("ACEMUSIC_DIT_PRECISION");
    const bool mixed = precision && std::string_view(precision) == "mixed";
    if (precision && !mixed && std::string_view(precision) != "f32")
        throw std::runtime_error("ACEMUSIC_DIT_PRECISION must be f32 or mixed");
    // Unset leaves the choice to the backend, which is known once the model loads.
    const auto requested = precision ? std::optional<bool>(mixed) : std::nullopt;
    // CUDA reads this when the model loads. f32 turns TF32 off, since its rounding compounds
    // across flow steps. Respect a value that was set before the first render.
    static const bool tf32_override = std::getenv("GGML_CUDA_TF32") != nullptr;
    if (!tf32_override) {
#ifdef _WIN32
        _putenv_s("GGML_CUDA_TF32", requested.value_or(true) ? "1" : "0");
#else
        setenv("GGML_CUDA_TF32", requested.value_or(true) ? "1" : "0", 1);
#endif
    }
    FlashFlow flow(model.c_str(), requested);
    auto start = std::chrono::steady_clock::now();
    int windows = 0;
    Floats result(total * 128);
    if (prefix.size() % 128 || prefix.size() >= result.size())
        throw std::runtime_error("invalid latent prefix length");
    const int prefix_frames = static_cast<int>(prefix.size() / 128);
    const int opening_frames = prefix.empty() && opening == FlowOpening::frames_768
        ? FlashFlow::max_frames : 256;
    constexpr int new_frames = 512;
    const int remaining = total - prefix_frames;
    const int first = std::min(remaining, prefix_frames ? new_frames : opening_frames);
    const int evaluations = (1 + (remaining - first + new_frames - 1) / new_frames) * (steps + ab3);
    int evaluated = 0;
    const int report_stride = std::max(1, evaluations / 100);
    if (evaluation_progress) evaluation_progress("flow", 0, evaluations);
    std::copy(prefix.begin(), prefix.end(), result.begin());
    // Each following window keeps up to 240 frames fixed, revisits the last
    // 16, then generates up to 512 new ones.
    for (int done = prefix_frames; done < total;) {
        if (progress) progress("flow", done, total);
        int overlap = std::min(done, 256);
        int begin = done - overlap;
        int end = std::min(total, done + (done ? new_frames : opening_frames));
        int redo = done == prefix_frames ? 0 : std::min(16, overlap);
        int locked = overlap - redo;
        Floats codes(music.begin() + begin * 2048, music.begin() + end * 2048);
        flow.prepare(text, codes);
        auto noise = flow_noise(end - begin, seed);
        auto previous = result.begin() + begin * 128;
        auto predict = [&](Floats &x, float t) {
            // The solver never mixes positions. Overwrite locked rows at
            // every evaluation, including the initial midpoint prediction.
            for (int k = 0; k < locked * 128; k++)
                x[k] = (1 - t) * previous[k] + t * noise[k];
            auto velocity = flow(x, t);
            if (evaluation_progress && (++evaluated % report_stride == 0 || evaluated == evaluations))
                evaluation_progress("flow", evaluated, evaluations);
            return velocity;
        };
        auto window = solve_flow(predict, noise, steps, ab3);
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
            windows * (steps + (ab3)),
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(),
            std::sqrt(sum / result.size()));
    return result;
}
