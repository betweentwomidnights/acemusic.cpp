#pragma once
#include "flash_graph.h"
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
namespace acemusic {
constexpr int music_base = 248077, music_count = 32768, vocab_size = music_base + music_count;

enum class Output { Prefill, TextLogits, MusicLogits, Prompt, Lyrics, MusicEmbedding };

// Flash shares attention geometry across the LM and both causal text towers.
// A visit owns either a 3-sample convolution history and delta matrix, or a KV pair.
class FlashLM : private FlashGraph {
    struct Evaluation {
        Context context{nullptr, ggml_free};
        ggml_cgraph *graph = nullptr;
        T tokens = nullptr, initial = nullptr, positions = nullptr, mask = nullptr, result = nullptr;
        int kv_width = 0, text_rows = 0;
        Output output = Output::Prefill;
        std::array<AttentionWidth, 8> widths{};
        // Destroy capture state before releasing the graph context it references.
        std::unique_ptr<void, void (*)(ggml_backend_graph_partition_t)> partition{nullptr, nullptr};
    };

    std::optional<Evaluation> decode;
    const ggml_backend_graph_partition_i * partition_api;
    bool reuse_decode;

    const ggml_backend_graph_partition_i * find_partition_api() const {
        const auto *option = std::getenv("ACEMUSIC_LM_CUDA_REPLAY");
        if (dit || !option || std::strcmp(option, "1") != 0)
            return nullptr;
        auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(model.backend()));
        if (!reg || std::strcmp(ggml_backend_reg_name(reg), "CUDA") != 0)
            return nullptr;
        auto get_api = reinterpret_cast<ggml_backend_get_graph_partition_v1_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_graph_partition_v1"));
        return get_api ? get_api() : nullptr;
    }

    void partition_attention(Evaluation &eval) {
        auto nodes = ggml_graph_nodes(eval.graph);
        const int count = ggml_graph_n_nodes(eval.graph);
        std::vector<ggml_backend_graph_range> ranges;
        int next = 0;
        for (const auto &width : eval.widths) {
            int begin = count, end = 0;
            for (auto tensor : {width.keys, width.values, width.key_matrix, width.value_view,
                                width.scores, width.scaled, width.probabilities, width.value_matrix, width.attended}) {
                const auto node = std::find(nodes, nodes + count, tensor);
                if (node == nodes + count)
                    return;
                const int index = static_cast<int>(node - nodes);
                begin = std::min(begin, index);
                end = std::max(end, index + 1);
            }
            if (begin < next)
                return;
            if (begin > next)
                ranges.push_back({begin, GGML_BACKEND_GRAPH_RANGE_DEFAULT});
            ranges.push_back({end, GGML_BACKEND_GRAPH_RANGE_DYNAMIC});
            next = end;
        }
        if (next < count)
            ranges.push_back({count, GGML_BACKEND_GRAPH_RANGE_DEFAULT});
        eval.partition = {partition_api->create(model.backend(), eval.graph, ranges.data(), ranges.size()),
                          partition_api->free};
    }

    // Vulkan records its commands from the graph on every token, so a reused graph can change
    // width. ACEMUSIC_LM_GRAPH_REUSE=0 or 1 overrides the default for Vulkan and other backends.
    // Metal should work the same way but has not been tested, so it needs the 1.
    bool can_reuse_decode() const {
        const auto *option = std::getenv("ACEMUSIC_LM_GRAPH_REUSE");
        const bool on = option && std::strcmp(option, "1") == 0;
        auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(model.backend()));
        if (dit || !reg || (option && !on))
            return false;
        const std::string backend = ggml_backend_reg_name(reg);
        if (backend != "CUDA")
            return on || backend == "Vulkan";
        if (!on)
            return false;
        // CUDA capture assumes a fixed graph shape. Require a backend that
        // reports its capabilities and was built without that feature.
        auto get_features = reinterpret_cast<ggml_backend_get_features_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features"));
        if (!get_features)
            return false;
        auto features = get_features(reg);
        if (!features)
            return false;
        for (auto feature = features; feature->name; ++feature)
            if (std::strcmp(feature->name, "USE_GRAPHS") == 0)
                return false;
        return true;
    }

    T inject(T state, T write, T decay) {
        auto retained = ggml_mul(c, state, decay);
        auto dot = ggml_sum_rows(c, ggml_mul(c, retained, write));
        auto denom = ggml_scale_bias(c, ggml_sum_rows(c, ggml_sqr(c, write)), 1, 1e-6f);
        auto projected = ggml_mul(c, write, ggml_div(c, dot, denom));
        return ggml_add(c, ggml_sub(c, retained, projected), write);
    }

    void build_evaluation(Evaluation &eval, Output output, int text_rows, int kv_width) {
        eval.kv_width = kv_width;
        eval.output = output;
        eval.text_rows = text_rows;
        const bool embedding = output == Output::MusicEmbedding;
        const bool lyrics = output == Output::Lyrics;
        const bool music = output == Output::MusicLogits;
        const bool logits = output != Output::Prefill;
        constexpr size_t nodes = 8192;
        eval.context.reset(ggml_init({nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false),
                                     nullptr, true}));
        if (!eval.context)
            throw std::runtime_error("LM graph initialization failed");
        c = eval.context.get();
        graph = eval.graph = ggml_new_graph_custom(c, nodes, false);
        auto input = eval.tokens = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
        T result;
        if (embedding) {
            ggml_set_input(input);
            auto rows = ggml_get_rows(c, weight("model.embeddings.ace_music_token_embed"), input);
            result = linear(rows, "model.embeddings.ace_music_token_proj");
        } else {
            positions = eval.positions = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
            if (n > 1)
                eval.mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, past + n, n);
            causal_mask = eval.mask;
            eval.initial = dit ? nullptr : ggml_new_tensor_2d(c, GGML_TYPE_F32, 2048, n);
            for (auto t : {input, positions, eval.initial, causal_mask})
                if (t)
                    ggml_set_input(t);
            std::string prefix = dit ? (lyrics ? "lyrics_encoder." : "prompt_encoder.") : "lm.";
            auto embed = weight(prefix + "embed_tokens");
            auto h = ggml_get_rows(c, embed, input);
            auto step = dit ? nullptr : constant("loop.dt_bias");
            auto decay = dit ? nullptr : constant("loop.log_a");
            T write = nullptr;
            for (int i = 0; i < (dit ? 24 : 32); i++) {
                if (!dit && i == 8)
                    write = ggml_mul(c, linear(h, "loop.projection"), step);
                if (!dit && (i == 8 || i == 16))
                    h = inject(i == 8 ? eval.initial : h, write, decay);
                int layer = dit || i < 16 ? i : i - 8;
                auto p = prefix + (dit ? "blk." : "layers.") + std::to_string(layer) + ".";
                auto x = norm(h, p + "input_layernorm");
                auto width = kv_width ? &eval.widths[i / 4] : nullptr;
                auto y = i % 4 == 3 ? attention(x, p + "self_attn.", visits[i], nullptr, kv_width, width)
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
                auto head = embed;
                if (music)
                    head = ggml_view_2d(c, embed, 2048, music_count, embed->nb[1], music_base * embed->nb[1]);
                else if (text_rows)
                    head = ggml_view_2d(c, embed, 2048, text_rows, embed->nb[1], 0);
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
        eval.result = result;
    }

  public:
    struct ForwardTiming {
        using Clock = std::chrono::steady_clock;
        Clock::time_point stamp;
        double build = 0, allocate = 0, upload = 0, submit = 0, wait = 0, read = 0;
        size_t bytes = 0, graphs = 0;

        void mark(double &stage) {
            const auto now = Clock::now();
            stage += std::chrono::duration<double>(now - stamp).count();
            stamp = now;
        }
    };

    FlashLM(const char *path, int context, bool encoders = false, const char *device = nullptr)
        : FlashGraph(path, context, encoders, false, device), partition_api(find_partition_api()),
          reuse_decode(partition_api || can_reuse_decode()) {}

    bool on_cpu() const {
        return ggml_backend_dev_type(ggml_backend_get_device(model.backend())) == GGML_BACKEND_DEVICE_TYPE_CPU;
    }

    void reset() {
        decode.reset();
        past = 0;
        ggml_backend_buffer_clear(storage.get(), 0);
    }

    void reset(int context) {
        decode.reset();
        reset_context(context);
    }

    // Initial loop noise is indexed by absolute token position in the caller.
    std::vector<float> forward(const int32_t *ids, const float *noise, int count, Output output,
                               ForwardTiming *timing = nullptr, int text_rows = 0, bool incremental = false) {
        if (timing) timing->stamp = ForwardTiming::Clock::now();
        const bool embedding = output == Output::MusicEmbedding;
        if (dit != (embedding || output == Output::Lyrics || output == Output::Prompt) || (!dit && !noise))
            throw std::runtime_error("invalid Flash stage inputs");
        if (count < 1 || count > 512 || (!embedding && count > capacity - past))
            throw std::runtime_error("invalid batch size");
        int vocabulary = embedding ? music_count : (dit ? 248320 : vocab_size);
        for (int i = 0; i < count; i++)
            if (ids[i] < 0 || ids[i] >= vocabulary)
                throw std::runtime_error("invalid token");
        n = count;
        // Keep a single decode graph. Prefill and stage resets can change the cache
        // or reallocate its scratch buffer, so they invalidate this graph.
        constexpr int bucket = 128;
        const bool reusable = reuse_decode && incremental && count == 1;
        const int kv_width = reusable ? std::min(capacity, (past + bucket) / bucket * bucket) : 0;
        const bool rebuild = !reusable || !decode || decode->kv_width != kv_width ||
                             decode->output != output || decode->text_rows != text_rows;
        if (!reusable)
            decode.reset();
        else if (rebuild)
            decode.emplace();
        Evaluation transient;
        auto &eval = reusable ? *decode : transient;
        if (rebuild) {
            build_evaluation(eval, output, text_rows, kv_width);
            if (timing) ++timing->graphs;
        }
        if (timing) timing->mark(timing->build);
        if (rebuild && !ggml_gallocr_alloc_graph(alloc.get(), eval.graph))
            throw std::runtime_error("LM graph allocation failed");
        if (rebuild && reusable && partition_api) {
            partition_attention(eval);
            if (!eval.partition) {
                // A graph whose changing dimensions could not be isolated must use fresh allocations.
                reuse_decode = false;
                return forward(ids, noise, count, output, timing, text_rows, incremental);
            }
        }
        if (timing) timing->mark(timing->allocate);
        if (reusable) {
            for (auto &width : eval.widths)
                width.set(past + 1);
        }
        ggml_backend_tensor_set(eval.tokens, ids, 0, n * sizeof(*ids));
        if (eval.initial)
            ggml_backend_tensor_set(eval.initial, noise, 0, n * 2048 * sizeof(*noise));
        if (eval.positions) {
            if (n == 1) {
                const int32_t position = past;
                ggml_backend_tensor_set(eval.positions, &position, 0, sizeof(position));
            } else {
                std::vector<int32_t> pos(n);
                std::iota(pos.begin(), pos.end(), past);
                ggml_backend_tensor_set(eval.positions, pos.data(), 0, n * sizeof(int32_t));
            }
        }
        if (eval.mask) {
            // Query row i sees the cached prefix and current rows through i.
            const size_t columns = past + n;
            const auto blocked = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
            std::vector<ggml_fp16_t> mask(columns * n, ggml_fp32_to_fp16(0.f));
            for (int i = 0; i < n - 1; ++i)
                std::fill(mask.begin() + columns * i + past + i + 1,
                          mask.begin() + columns * (i + 1), blocked);
            ggml_backend_tensor_set(eval.mask, mask.data(), 0, ggml_nbytes(eval.mask));
        }
        if (timing) timing->mark(timing->upload);
        const auto status = eval.partition ? partition_api->compute_async(eval.partition.get())
                                           : ggml_backend_graph_compute_async(model.backend(), eval.graph);
        if (timing) timing->mark(timing->submit);
        ggml_backend_synchronize(model.backend());
        if (timing) timing->mark(timing->wait);
        if (status != GGML_STATUS_SUCCESS)
            throw std::runtime_error("LM compute failed");
        if (!embedding)
            past += n;
        const auto result = eval.result;
        std::vector<float> values(ggml_nelements(result));
        ggml_backend_tensor_get(result, values.data(), 0, ggml_nbytes(result));
        if (timing) {
            timing->bytes += ggml_nbytes(result);
            timing->mark(timing->read);
        }
        return values;
    }
};
} // namespace acemusic
