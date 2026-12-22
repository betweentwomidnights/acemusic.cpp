#pragma once
#include "flash_graph.h"
#include <cmath>
#include <optional>

namespace acemusic {
using Floats = std::vector<float>;

// A fixed-shape graph can be replayed for every velocity evaluation in a window.
class FlashFlow : private FlashGraph {
    Context context{nullptr, ggml_free};
    T value, time, velocity;
    int frames;

    T affine(T x, const std::string &name) { return ggml_add(c, linear(x, name), model.get(name + ".bias")); }
    T rows(T x, int start, int count) { return ggml_view_2d(c, x, 2048, count, 2048 * 4, start * 2048 * 4); }
    T refine(const std::string &p, T mixed, T query, int width) {
        // Each head reads a 16-row learned memory, on audio positions only.
        int heads = 2048 / width;
        auto split = [&](T x, int count) {
            return ggml_permute(c, ggml_reshape_3d(c, x, width, heads, count), 0, 2, 1, 3);
        };
        auto q = split(rows(query, n - frames, frames), frames);
        auto keys = split(model.get(p + "refiner_key"), 16);
        auto values = split(model.get(p + "refiner_value"), 16);
        auto scores = ggml_soft_max(c, ggml_scale(c, product(keys, q), 1.f / std::sqrt(float(width))));
        auto update = product(ggml_cont(c, ggml_transpose(c, values)), scores);
        update = ggml_cont_2d(c, ggml_permute(c, update, 0, 2, 1, 3), 2048, frames);
        update = ggml_mul(c, update, model.get(p + "refiner_scale"));
        auto audio = ggml_add(c, rows(mixed, n - frames, frames), update);
        return ggml_concat(c, rows(mixed, 0, n - frames), audio, 1);
    }
    T block(T h, int i, T reverse) {
        auto p = "model.blk." + std::to_string(i) + ".";
        bool full = i % 4 == 3, backward = !full && i % 2;
        T q = nullptr;
        auto x = norm(h, p + "input_layernorm");
        if (backward)
            x = ggml_get_rows(c, x, reverse);
        // Only the LM and causal text encoders persist state. Flow scans
        // start from the same immutable zero history on every layer and step.
        auto y = full ? attention(x, p + "self_attn.", visits[0], i >= 18 ? &q : nullptr)
                      : delta(x, p + "linear_attn.", visits[0], i >= 18 ? &q : nullptr);
        if (backward)
            y = ggml_get_rows(c, y, reverse);
        if (q) {
            q = ggml_reshape_2d(c, q, 2048, n);
            if (backward)
                q = ggml_get_rows(c, q, reverse);
            y = refine(p, y, q, full ? 256 : 128);
        }
        h = ggml_add(c, h, y);
        x = norm(h, p + "post_attention_layernorm");
        auto gate = ggml_silu(c, linear(x, p + "mlp.gate_proj"));
        auto mlp = ggml_mul(c, gate, linear(x, p + "mlp.up_proj"));
        return ggml_add(c, h, linear(mlp, p + "mlp.down_proj"));
    }

  public:
    static constexpr int max_frames = 768;

    // Without a choice, Metal multiplies in mixed precision and other backends in FP32.
    explicit FlashFlow(const char *path, std::optional<bool> mixed_precision = {})
        : FlashGraph(path, 4096, true, true), frames(0) {
        const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(model.backend()));
        const bool metal = reg && std::string(ggml_backend_reg_name(reg)) == "MTL";
        mixed = mixed_precision.value_or(metal);
    }

    void prepare(const Floats &text, const Floats &music) {
        frames = int(music.size() / 2048);
        n = int(text.size() / 2048) + 2 + frames;
        if (text.empty() || text.size() % 2048 || music.size() % 2048 || frames < 1 || frames > max_frames ||
            n > capacity)
            throw std::runtime_error("expected one Flash window and projected conditions");
        constexpr size_t nodes = 8192;
        context.reset(ggml_init(
            {nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false), nullptr, true}));
        if (!context)
            throw std::runtime_error("flow graph initialization failed");
        c = context.get();
        graph = ggml_new_graph_custom(c, nodes, false);
        positions = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
        auto reverse = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
        auto marks = ggml_new_tensor_1d(c, GGML_TYPE_I32, frames);
        auto mask = ggml_new_tensor_1d(c, GGML_TYPE_I32, frames);
        auto cond = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, n - frames - 2);
        auto codes = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, frames);
        value = ggml_new_tensor_2d(c, GGML_TYPE_F32, 128, frames);
        time = ggml_new_tensor_1d(c, GGML_TYPE_F32, 256);
        // Keep constants live across graph replays. Otherwise the allocator
        // may reuse their addresses for intermediates after the first read.
        for (auto input : {positions, reverse, marks, mask, cond, codes, value, time}) {
            ggml_set_input(input);
            ggml_set_output(input);
        }
        auto source = ggml_view_2d(c, model.get("silence_latents"), 128, frames, 128 * 4, 0);
        auto targets = affine(value, "model.target_proj");
        auto sources = affine(source, "model.src_proj");
        auto maskRows = ggml_get_rows(c, weight("model.embeddings.mask_embed"), mask);
        auto timeRows = ggml_get_rows(c, weight("model.embeddings.time_embed"), marks);
        auto packed =
            ggml_concat(c, ggml_concat(c, targets, sources, 0), ggml_concat(c, maskRows, timeRows, 0), 0);
        auto proj = ggml_reshape_2d(c, weight("model.proj_in"), 8192, 2048);
        auto audio = ggml_add(c, product(proj, packed), model.get("model.proj_in.bias"));
        audio = ggml_add(c, audio, codes);
        auto t = affine(ggml_silu(c, affine(time, "model.t_embed.mlp.0")), "model.t_embed.mlp.2");
        auto vocal = model.get("model.vocal_ref_encoder.null_token");
        auto h = ggml_concat(c, ggml_concat(c, cond, ggml_concat(c, vocal, t, 1), 1), audio, 1);
        for (int i = 0; i < 24; i++)
            h = block(h, i, reverse);
        h = norm(rows(h, n - frames, frames), "model.final_norm");
        // proj_out is a ConvTranspose1d with kernel size one.
        auto out = ggml_reshape_2d(c, weight("model.proj_out"), 2048, 2048);
        h = ggml_add(c, product(ggml_cont(c, ggml_transpose(c, out)), h), model.get("model.proj_out.bias"));
        velocity = affine(h, "model.flow_head");
        ggml_build_forward_expand(graph, velocity);
        if (!ggml_gallocr_alloc_graph(alloc.get(), graph))
            throw std::runtime_error("flow graph allocation failed");
        std::vector<int32_t> pos(n), mark(frames), active(frames, 1);
        std::iota(pos.begin(), pos.end(), 0);
        for (int j = 0; j < frames; j += 5)
            mark[j] = j / 5 + 1;
        auto put = [](T t, const void *data) { ggml_backend_tensor_set(t, data, 0, ggml_nbytes(t)); };
        put(positions, pos.data());
        std::reverse(pos.begin(), pos.end());
        put(reverse, pos.data());
        put(marks, mark.data());
        put(mask, active.data());
        put(cond, text.data());
        put(codes, music.data());
        fprintf(stderr, "[flow] %d audio rows, %d packed rows, %.1f MiB graph workspace\n", frames, n,
                ggml_gallocr_get_buffer_size(alloc.get(), 0) / 1048576.);
    }

    Floats operator()(const Floats &x, float t) {
        if (x.size() != size_t(frames) * 128)
            throw std::runtime_error("incorrect latent length");
        float embedding[256];
        for (int i = 0; i < 128; i++) {
            float angle = t * std::exp(-std::log(10000.f) * i / 128);
            embedding[i] = std::cos(angle);
            embedding[i + 128] = std::sin(angle);
        }
        ggml_backend_tensor_set(time, embedding, 0, sizeof(embedding));
        ggml_backend_tensor_set(value, x.data(), 0, x.size() * 4);
        if (ggml_backend_graph_compute(model.backend(), graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("flow execution failed");
        Floats result(x.size());
        ggml_backend_tensor_get(velocity, result.data(), 0, result.size() * 4);
        for (float v : result)
            if (!std::isfinite(v))
                throw std::runtime_error("nonfinite velocity");
        return result;
    }
};
} // namespace acemusic
