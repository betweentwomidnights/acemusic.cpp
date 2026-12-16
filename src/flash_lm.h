#pragma once
#include "flash_graph.h"
#include <limits>
namespace acemusic {
constexpr int music_base = 248077, music_count = 32768, vocab_size = music_base + music_count;

enum class Output { Prefill, TextLogits, MusicLogits, Prompt, Lyrics, MusicEmbedding };

// Flash shares attention geometry across the LM and both causal text towers.
// A visit owns either a 3-sample convolution history and delta matrix, or a KV pair.
class FlashLM : private FlashGraph {
    T inject(T state, T write, T decay) {
        auto retained = ggml_mul(c, state, decay);
        auto dot = ggml_sum_rows(c, ggml_mul(c, retained, write));
        auto denom = ggml_scale_bias(c, ggml_sum_rows(c, ggml_sqr(c, write)), 1, 1e-6f);
        auto projected = ggml_mul(c, write, ggml_div(c, dot, denom));
        return ggml_add(c, ggml_sub(c, retained, projected), write);
    }

  public:
    FlashLM(const char *path, int context, bool encoders = false, const char *device = nullptr)
        : FlashGraph(path, context, encoders, false, device) {}

    bool on_cpu() const {
        return ggml_backend_dev_type(ggml_backend_get_device(model.backend())) == GGML_BACKEND_DEVICE_TYPE_CPU;
    }

    void reset() {
        past = 0;
        ggml_backend_buffer_clear(storage.get(), 0);
    }

    // Initial loop noise is indexed by absolute token position in the caller.
    std::vector<float> forward(const int32_t *ids, const float *noise, int count, Output output) {
        const bool embedding = output == Output::MusicEmbedding;
        const bool lyrics = output == Output::Lyrics;
        const bool music = output == Output::MusicLogits;
        const bool logits = output != Output::Prefill;
        if (dit != (embedding || lyrics || output == Output::Prompt) || (!dit && !noise))
            throw std::runtime_error("invalid Flash stage inputs");
        if (count < 1 || count > 512 || (!embedding && count > capacity - past))
            throw std::runtime_error("invalid batch size");
        int vocabulary = embedding ? music_count : (dit ? 248320 : vocab_size);
        for (int i = 0; i < count; i++)
            if (ids[i] < 0 || ids[i] >= vocabulary)
                throw std::runtime_error("invalid token");
        n = count;
        constexpr size_t nodes = 8192;
        Context ctx(ggml_init({nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false),
                               nullptr, true}),
                    ggml_free);
        if (!ctx)
            throw std::runtime_error("LM graph initialization failed");
        c = ctx.get();
        graph = ggml_new_graph_custom(c, nodes, false);
        auto input = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
        T result, initial = nullptr;
        if (embedding) {
            ggml_set_input(input);
            auto rows = ggml_get_rows(c, weight("model.embeddings.ace_music_token_embed"), input);
            result = linear(rows, "model.embeddings.ace_music_token_proj");
        } else {
            positions = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
            causal_mask = n > 1 ? ggml_new_tensor_2d(c, GGML_TYPE_F16, past + n, n) : nullptr;
            initial = dit ? nullptr : ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, n);
            for (auto t : {input, positions, initial, causal_mask})
                if (t)
                    ggml_set_input(t);
            std::string prefix = dit ? (lyrics ? "lyrics_encoder." : "prompt_encoder.") : "lm.";
            auto embed = weight(prefix + "embed_tokens");
            auto h = ggml_get_rows(c, embed, input);
            auto step = dit ? nullptr : ggml_softplus(c, model.get("loop.dt_bias"));
            auto decay =
                dit ? nullptr
                    : ggml_exp(c, ggml_neg(c, ggml_mul(c, step, ggml_exp(c, model.get("loop.log_a")))));
            T write = nullptr;
            for (int i = 0; i < (dit ? 24 : 32); i++) {
                if (!dit && i == 8)
                    write = ggml_mul(c, linear(h, "loop.projection"), step);
                if (!dit && (i == 8 || i == 16))
                    h = inject(i == 8 ? initial : h, write, decay);
                int layer = dit || i < 16 ? i : i - 8;
                auto p = prefix + (dit ? "blk." : "layers.") + std::to_string(layer) + ".";
                auto x = norm(h, p + "input_layernorm");
                auto y = i % 4 == 3 ? attention(x, p + "self_attn.", visits[i])
                                    : delta(x, p + "linear_attn.", visits[i]);
                h = ggml_add(c, h, y);
                x = norm(h, p + "post_attention_layernorm");
                auto mlp =
                    ggml_mul(c, ggml_silu(c, linear(x, p + "mlp.gate_proj")), linear(x, p + "mlp.up_proj"));
                h = ggml_add(c, h, linear(mlp, p + "mlp.down_proj"));
            }
            if (dit) {
                std::string projection = lyrics ? "model.lyric_proj" : "model.prompt_proj";
                result = ggml_add(c, linear(norm(h, prefix + "norm"), projection),
                                  model.get(projection + ".bias"));
            } else {
                auto last = ggml_view_1d(c, h, 2048, (n - 1) * h->nb[1]);
                auto head =
                    music ? ggml_view_2d(c, embed, 2048, music_count, embed->nb[1], music_base * embed->nb[1])
                          : embed;
                auto final = norm(last, "lm.norm");
                result = logits ? ggml_mul_mat(c, head, final) : last;
                if (music && logits) {
                    // Append the two EOS logits after the raw music vocabulary.
                    for (int id : {248044, 248046}) {
                        auto row = ggml_view_1d(c, embed, 2048, id * embed->nb[1]);
                        result = ggml_concat(c, result, ggml_mul_mat(c, row, final), 0);
                    }
                }
            }
        }
        ggml_build_forward_expand(graph, result);
        // Re-plan for each prefix length, including the in-place state copies.
        if (!ggml_gallocr_alloc_graph(alloc.get(), graph))
            throw std::runtime_error("LM graph allocation failed");
        std::vector<int32_t> pos(n);
        std::iota(pos.begin(), pos.end(), past);
        ggml_backend_tensor_set(input, ids, 0, n * 4);
        if (!dit)
            ggml_backend_tensor_set(initial, noise, 0, n * 2048 * 4);
        if (!embedding)
            ggml_backend_tensor_set(positions, pos.data(), 0, n * 4);
        if (!embedding && causal_mask) {
            // Query row i sees the cached prefix and current rows through i.
            const size_t columns = past + n;
            const auto blocked = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
            std::vector<ggml_fp16_t> mask(columns * n, ggml_fp32_to_fp16(0.f));
            for (int i = 0; i < n - 1; ++i)
                std::fill(mask.begin() + columns * i + past + i + 1,
                          mask.begin() + columns * (i + 1), blocked);
            ggml_backend_tensor_set(causal_mask, mask.data(), 0, ggml_nbytes(causal_mask));
        }
        if (ggml_backend_graph_compute(model.backend(), graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("LM compute failed");
        if (!embedding)
            past += n;
        std::vector<float> values(ggml_nelements(result));
        ggml_backend_tensor_get(result, values.data(), 0, ggml_nbytes(result));
        return values;
    }
};
} // namespace acemusic
