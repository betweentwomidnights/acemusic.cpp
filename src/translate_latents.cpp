#include "gguf_model.h"
#include "ggml-alloc.h"

#include <fstream>
#include <cmath>

namespace {
using Tensor = ggml_tensor*;
using acemusic::detail::GgufModel;

struct Translator {
    ggml_context* ctx;
    const GgufModel& model;

    Tensor conv(Tensor x, const std::string& name, int dilation = 1) {
        auto weight = model.get(name + ".weight");
        auto bias = model.get(name + ".bias");
        auto y = ggml_conv_1d(ctx, weight, x, 1, (weight->ne[0] / 2) * dilation, dilation);
        return ggml_add(ctx, y, ggml_reshape_2d(ctx, bias, 1, bias->ne[0]));
    }

    Tensor norm(Tensor x, const std::string& name) {
        const auto time = x->ne[0];
        const auto channels = x->ne[1];
        auto values = ggml_reshape_3d(ctx, x, time, 1, channels);
        auto normalized = ggml_group_norm(ctx, values, 8, 1e-5f);
        auto weights = ggml_reshape_2d(ctx, model.get(name + ".weight"), 1, channels);
        auto bias = ggml_reshape_2d(ctx, model.get(name + ".bias"), 1, channels);
        return ggml_add(ctx, ggml_mul(ctx, ggml_reshape_2d(ctx, normalized, time, channels), weights), bias);
    }

    Tensor build(Tensor input) {
        auto normalized = ggml_div(ctx, ggml_sub(ctx, input, model.get("norm.yue_mean")),
                                   model.get("norm.yue_std"));
        auto x = conv(ggml_cont(ctx, ggml_transpose(ctx, normalized)), "inp");
        for (int i = 0; i < 12; ++i) {
            auto block = "blocks." + std::to_string(i);
            auto v = conv(norm(x, block + ".norm"), block + ".conv", 1 << (i % 4));
            x = ggml_add(ctx, x, conv(ggml_gelu_erf(ctx, v), block + ".mix"));
        }
        auto result = conv(norm(x, "out.0"), "out.1");
        result = ggml_cont(ctx, ggml_transpose(ctx, result));
        return ggml_add(ctx, ggml_mul(ctx, result, model.get("norm.flash_std")),
                        model.get("norm.flash_mean"));
    }
};
}

int main(int argc, char** argv) try {
    if (argc != 4)
        throw std::runtime_error("usage: acemusic-translate-latents translator.gguf yue2-means.f32 flash-latents.f32");
    std::ifstream stream(argv[2], std::ios::binary | std::ios::ate);
    const auto bytes = stream.tellg();
    constexpr int input_frame = 64 * sizeof(float);
    if (bytes <= 0 || bytes % input_frame || bytes / input_frame > 15000)
        throw std::runtime_error("expected 1–15000 rows of 64 float32 posterior means");
    const auto count = static_cast<int>(bytes / input_frame);
    std::vector<float> input(count * 64);
    if (!stream.seekg(0).read(reinterpret_cast<char*>(input.data()), bytes))
        throw std::runtime_error("read latent input failed");
    for (auto value : input)
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite latent input");
    const auto model = acemusic::detail::load_gguf_raw(argv[1]);
    if (model.string("acemusic.stage") != "latent-translator")
        throw std::runtime_error("expected Flash latent translator GGUF");
    constexpr size_t nodes = 768;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> context(ggml_init({
        nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false), nullptr, true
    }), ggml_free);
    auto ctx = context.get();
    if (!ctx) throw std::runtime_error("cannot allocate translator graph");
    auto graph = ggml_new_graph_custom(ctx, nodes, false);
    auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, count);
    ggml_set_input(x);
    auto y = Translator{ctx, model}.build(x);
    ggml_build_forward_expand(graph, y);
    auto backend = model.backend();
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), ggml_gallocr_free);
    if (!ggml_gallocr_alloc_graph(allocator.get(), graph))
        throw std::runtime_error("cannot allocate translator buffers");
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("translator compute failed");
    std::vector<float> output(count * 128);
    ggml_backend_tensor_get(y, output.data(), 0, ggml_nbytes(y));
    for (auto value : output)
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite translated latent");
    std::ofstream file(argv[3], std::ios::binary);
    if (!file.write(reinterpret_cast<const char*>(output.data()), output.size() * sizeof(float)))
        throw std::runtime_error("write latent output failed");
    return 0;
} catch (const std::exception& error) {
    fprintf(stderr, "%s\n", error.what());
    return 1;
}
