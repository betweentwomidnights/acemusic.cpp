// MERT2 graph adapted from yue2.cpp (MIT, betweentwomidnights).
#include "gguf_model.h"
#include "ggml-alloc.h"
#include "audio_limits.h"
#include "mert2_frontend.h"
#include "wav.h"
#include "resample.h"

#include <array>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <deque>

namespace {
using acemusic::detail::GgufModel;
namespace detail = acemusic::detail;
constexpr float subsampling_norm_epsilon = 1e-6f;
constexpr float conformer_norm_epsilon = 1e-5f;
ggml_tensor * named(detail::GgufModel & model, const std::string & name) {
    return model.get("mert2." + name);
}

ggml_tensor * add_bias(ggml_context * context, ggml_tensor * value, ggml_tensor * bias) {
    return bias ? ggml_add(context, value, bias) : value;
}

ggml_tensor * layer_norm(
    ggml_context * context,
    ggml_tensor * value,
    ggml_tensor * weight,
    ggml_tensor * bias,
    float epsilon = subsampling_norm_epsilon) {
    return ggml_add(context, ggml_mul(context, ggml_norm(context, value, epsilon), weight), bias);
}

ggml_tensor * conv1d_channels_first(
    ggml_context * context,
    ggml_tensor * value,
    ggml_tensor * weight,
    ggml_tensor * bias,
    int stride,
    int padding,
    bool depthwise) {
    // GGML convolution uses [time, channels], while LayerNorm and Linear are
    // most natural as [channels, time]. Keep one canonical external layout and
    // make both transitions explicit.
    auto * time_major = ggml_cont(context, ggml_transpose(context, value));
    auto * convolved = depthwise
        ? ggml_conv_1d_dw(context, weight, time_major, stride, padding, 1)
        : ggml_conv_1d(context, weight, time_major, stride, padding, 1);
    auto * channels_first = ggml_cont(context, ggml_transpose(context, convolved));
    return add_bias(context, channels_first, bias);
}

ggml_tensor * linear(
    ggml_context * context,
    ggml_tensor * value,
    ggml_tensor * weight,
    ggml_tensor * bias) {
    return add_bias(context, ggml_mul_mat(context, weight, value), bias);
}

ggml_tensor * global_response_norm(
    ggml_context * context,
    ggml_tensor * value,
    ggml_tensor * weight,
    ggml_tensor * bias,
    ggml_tensor * epsilon) {
    auto * time_major = ggml_cont(context, ggml_transpose(context, value));
    auto * squared = ggml_sqr(context, time_major);
    auto * magnitude = ggml_sqrt(context, ggml_sum_rows(context, squared));
    magnitude = ggml_reshape_1d(context, magnitude, value->ne[0]);
    auto * channel_mean = ggml_mean(context, magnitude);
    auto * normalized = ggml_div(context, magnitude, ggml_add(context, channel_mean, epsilon));

    auto * weight_f32 = ggml_reshape_1d(context, ggml_cast(context, weight, GGML_TYPE_F32), value->ne[0]);
    auto * bias_f32 = ggml_reshape_1d(context, ggml_cast(context, bias, GGML_TYPE_F32), value->ne[0]);
    auto * response = ggml_mul(context, value, normalized);
    response = ggml_mul(context, response, weight_f32);
    return ggml_add(context, ggml_add(context, response, bias_f32), value);
}

ggml_tensor * convnext_layer(
    ggml_context * context,
    detail::GgufModel & model,
    ggml_tensor * value,
    int block,
    int layer,
    ggml_tensor * epsilon) {
    const std::string prefix = "sub." + std::to_string(block) +
        ".convnext_layers." + std::to_string(layer);
    auto * residual = value;
    value = conv1d_channels_first(
        context,
        value,
        named(model, prefix + ".depthwise_block.1.weight"),
        named(model, prefix + ".depthwise_block.1.bias"),
        1,
        3,
        true);
    value = layer_norm(
        context,
        value,
        named(model, prefix + ".pointwise_block.0.weight"),
        named(model, prefix + ".pointwise_block.0.bias"));
    value = linear(
        context,
        value,
        named(model, prefix + ".pointwise_block.1.weight"),
        named(model, prefix + ".pointwise_block.1.bias"));
    value = ggml_gelu_erf(context, value);
    value = global_response_norm(
        context,
        value,
        named(model, prefix + ".pointwise_block.3.weight"),
        named(model, prefix + ".pointwise_block.3.bias"),
        epsilon);
    value = linear(
        context,
        value,
        named(model, prefix + ".pointwise_block.4.weight"),
        named(model, prefix + ".pointwise_block.4.bias"));
    return ggml_add(context, residual, value);
}

ggml_tensor * attention_f32(
    ggml_context * context,
    ggml_tensor * query,
    ggml_tensor * key,
    ggml_tensor * value,
    ggml_tensor * mask,
    float scale) {
    auto * scores = ggml_mul_mat(context, key, query);
    scores = ggml_soft_max_ext(context, scores, mask, scale, 0.0F);
    auto * value_transposed = ggml_cont(context, ggml_transpose(context, value));
    auto * attended = ggml_mul_mat(context, value_transposed, scores);
    return ggml_cont(context, ggml_permute(context, attended, 0, 2, 1, 3));
}

ggml_tensor * apply_half_split_rope(
    ggml_context * context,
    ggml_tensor * value,
    ggml_tensor * cosine,
    ggml_tensor * sine) {
    const std::int64_t half = value->ne[0] / 2;
    auto * first = ggml_cont(context, ggml_view_3d(
        context, value, half, value->ne[1], value->ne[2], value->nb[1], value->nb[2], 0));
    auto * second = ggml_cont(context, ggml_view_3d(
        context, value, half, value->ne[1], value->ne[2], value->nb[1], value->nb[2],
        static_cast<std::size_t>(half) * value->nb[0]));
    auto * rotated_first = ggml_sub(
        context, ggml_mul(context, first, cosine), ggml_mul(context, second, sine));
    auto * rotated_second = ggml_add(
        context, ggml_mul(context, second, cosine), ggml_mul(context, first, sine));
    return ggml_concat(context, rotated_first, rotated_second, 0);
}

ggml_tensor * self_attention(
    ggml_context * context,
    detail::GgufModel & model,
    ggml_tensor * value,
    ggml_tensor * cosine,
    ggml_tensor * sine,
    int layer,
    ggml_tensor * mask) {
    constexpr int width = 1024;
    constexpr int heads = 16;
    constexpr int head_width = width / heads;
    const std::string prefix = "layers." + std::to_string(layer) + ".attn.";
    auto project = [&](const char * name) {
        return linear(
            context,
            value,
            named(model, prefix + name + ".weight"),
            named(model, prefix + name + ".bias"));
    };
    auto * query = ggml_reshape_3d(context, project("query_proj"), head_width, heads, value->ne[1]);
    auto * key = ggml_reshape_3d(context, project("key_proj"), head_width, heads, value->ne[1]);
    auto * projected_value = ggml_reshape_3d(context, project("value_proj"), head_width, heads, value->ne[1]);

    query = apply_half_split_rope(context, query, cosine, sine);
    key = apply_half_split_rope(context, key, cosine, sine);

    query = ggml_permute(context, query, 0, 2, 1, 3);
    key = ggml_permute(context, key, 0, 2, 1, 3);
    projected_value = ggml_permute(context, projected_value, 0, 2, 1, 3);
    constexpr float scale = 0.125F;
    auto * attended = attention_f32(context, query, key, projected_value, mask, scale);
    attended = ggml_reshape_2d(context, attended, width, value->ne[1]);
    return linear(
        context,
        attended,
        named(model, prefix + "out_proj.weight"),
        named(model, prefix + "out_proj.bias"));
}

ggml_tensor * feed_forward(
    ggml_context * context,
    detail::GgufModel & model,
    ggml_tensor * value,
    int layer,
    const char * module) {
    const std::string prefix = "layers." + std::to_string(layer) + "." + module + ".";
    value = linear(context, value, named(model, prefix + "w_1.weight"), named(model, prefix + "w_1.bias"));
    value = ggml_gelu_erf(context, value);
    return linear(context, value, named(model, prefix + "w_2.weight"), named(model, prefix + "w_2.bias"));
}

ggml_tensor * convolution_module(
    ggml_context * context,
    detail::GgufModel & model,
    ggml_tensor * value,
    int layer) {
    const std::string prefix = "layers." + std::to_string(layer) + ".conv_module.";
    value = layer_norm(
        context,
        value,
        named(model, prefix + "layer_norm.weight"),
        named(model, prefix + "layer_norm.bias"),
        conformer_norm_epsilon);

    auto * first_weight = named(model, prefix + "conv_block.1.weight");
    first_weight = ggml_reshape_2d(context, first_weight, 1024, 2048);
    auto * projected = ggml_mul_mat(context, first_weight, value);
    auto * first = ggml_cont(context, ggml_view_2d(
        context, projected, 1024, projected->ne[1], projected->nb[1], 0));
    auto * gate = ggml_cont(context, ggml_view_2d(
        context, projected, 1024, projected->ne[1], projected->nb[1], 1024 * projected->nb[0]));
    value = ggml_mul(context, first, ggml_sigmoid(context, gate));

    value = conv1d_channels_first(
        context,
        value,
        named(model, prefix + "conv_block.3.weight"),
        nullptr,
        1,
        15,
        true);
    value = layer_norm(
        context,
        value,
        named(model, prefix + "conv_block.4.1.weight"),
        named(model, prefix + "conv_block.4.1.bias"),
        conformer_norm_epsilon);
    value = ggml_gelu_erf(context, value);
    auto * last_weight = named(model, prefix + "conv_block.6.weight");
    last_weight = ggml_reshape_2d(context, last_weight, 1024, 1024);
    return ggml_mul_mat(context, last_weight, value);
}

ggml_tensor * conformer_layer(
    ggml_context * context,
    detail::GgufModel & model,
    ggml_tensor * value,
    ggml_tensor * cosine,
    ggml_tensor * sine,
    int layer,
    ggml_tensor * mask) {
    const std::string prefix = "layers." + std::to_string(layer) + ".";
    auto normalized = [&](const char * module, ggml_tensor * input) {
        return layer_norm(
            context,
            input,
            named(model, prefix + module + ".weight"),
            named(model, prefix + module + ".bias"),
            conformer_norm_epsilon);
    };

    auto * branch = feed_forward(context, model, normalized("ffn1_layer_norm", value), layer, "ffn1");
    value = ggml_add(context, value, ggml_scale(context, branch, 0.5F));
    branch = self_attention(context, model, normalized("attn_layer_norm", value), cosine, sine, layer, mask);
    value = ggml_add(context, value, branch);
    value = ggml_add(context, value, convolution_module(context, model, value, layer));
    branch = feed_forward(context, model, normalized("ffn2_layer_norm", value), layer, "ffn2");
    value = ggml_add(context, value, ggml_scale(context, branch, 0.5F));
    return normalized("final_layer_norm", value);
}


void fit_level(std::vector<float>& mono) {
    constexpr int frame = 960;
    std::vector<double> energy(mono.size() / frame);
    for (size_t i = 0; i < energy.size(); ++i) {
        const auto* x = mono.data() + i * frame;
        energy[i] = std::inner_product(x, x + frame, x, 0.) / frame;
    }
    const double gate = *std::max_element(energy.begin(), energy.end()) * 1e-4;
    double sum = 0;
    size_t count = 0;
    for (auto value : energy) {
        if (value > gate) { sum += value; ++count; }
    }
    if (!count) return;
    const double level = 10 * std::log10(sum / count);
    const double gain_db = std::clamp(level, -19., -13.) - level;
    if (std::abs(gain_db) < .5) return;
    const auto gain = static_cast<float>(std::pow(10., gain_db / 20));
    float peak = 0;
    for (float& value : mono) {
        value *= gain;
        peak = std::max(peak, std::abs(value));
    }
    if (peak <= .98f) return;
    constexpr size_t radius = 240;
    std::vector<float> required(mono.size()), smoothed(mono.size());
    for (size_t i = 0; i < mono.size(); ++i) required[i] = std::min(1.f, .98f / std::max(1e-9f, std::abs(mono[i])));
    std::deque<size_t> minima;
    for (size_t j = 0, i = 0; i < mono.size(); ++i) {
        const auto lo = i > radius ? i - radius : 0;
        const auto hi = std::min(mono.size(), i + radius + 1);
        for (; j < hi; ++j) {
            while (!minima.empty() && required[minima.back()] >= required[j]) minima.pop_back();
            minima.push_back(j);
        }
        while (minima.front() < lo) minima.pop_front();
        smoothed[i] = required[minima.front()];
    }
    std::vector<double> sums(mono.size() + 1);
    for (size_t i = 0; i < smoothed.size(); ++i) sums[i + 1] = sums[i] + smoothed[i];
    for (size_t i = 0; i < mono.size(); ++i) {
        const auto lo = i > radius ? i - radius : 0;
        const auto hi = std::min(mono.size(), i + radius + 1);
        mono[i] *= static_cast<float>((sums[hi] - sums[lo]) / (hi - lo));
    }
}

std::vector<int32_t> tokenize(GgufModel& model, const acemusic::mert2::LogMelFeatures& mel) {
    constexpr size_t nodes = 4096;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> owner(ggml_init({
        nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false), nullptr, true
    }), ggml_free);
    auto* ctx = owner.get();
    if (!ctx) throw std::runtime_error("cannot allocate MERT2 graph");
    auto* graph = ggml_new_graph_custom(ctx, nodes, false);
    auto* input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, mel.bins, mel.frames);
    auto* epsilon = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_set_input(input);
    ggml_set_input(epsilon);
    auto* encoded = ggml_div(ctx, ggml_sub(ctx, input, named(model, "feature_extractor.mel_mean")),
                            named(model, "feature_extractor.mel_std"));
    constexpr std::array<int, 3> depths = {3, 4, 5};
    for (int block = 0; block < 3; ++block) {
        if (block) {
            const auto prefix = "sub." + std::to_string(block) + ".resampling_layer.";
            encoded = layer_norm(ctx, encoded, named(model, prefix + "0.weight"), named(model, prefix + "0.bias"));
            encoded = conv1d_channels_first(ctx, encoded, named(model, prefix + "2.weight"),
                                            named(model, prefix + "2.bias"), 2, 0, false);
        }
        for (int layer = 0; layer < depths[block]; ++layer)
            encoded = convnext_layer(ctx, model, encoded, block, layer, epsilon);
    }
    const auto frames = encoded->ne[1];
    auto* cosine = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 1, frames);
    auto* sine = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 32, 1, frames);
    auto* mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, frames, frames);
    for (auto* tensor : {cosine, sine, mask}) ggml_set_input(tensor);
    for (int i = 0; i < 14; ++i)
        encoded = conformer_layer(ctx, model, encoded, cosine, sine, i, mask);
    encoded = ggml_cast(ctx, ggml_cast(ctx, encoded, GGML_TYPE_F16), GGML_TYPE_F32);

    auto param = [&](const char* name) { return model.get(std::string("head.") + name); };
    auto* normalized = layer_norm(ctx, encoded, param("adapter.norm.weight"), param("adapter.norm.bias"), 1e-5f);
    auto* gate = ggml_silu(ctx, ggml_mul_mat(ctx, param("adapter.gate.weight"), normalized));
    auto* up = ggml_mul_mat(ctx, param("adapter.up.weight"), normalized);
    auto* adapted = ggml_add(ctx, encoded, ggml_mul_mat(ctx, param("adapter.down.weight"), ggml_mul(ctx, gate, up)));
    auto* projected = linear(ctx, adapted, param("proj.weight"), param("proj.bias"));
    // The positive softmax temperature and query norm cannot change argmax.
    auto* book = param("codebook");
    auto* lengths = ggml_sqrt(ctx, ggml_sum_rows(ctx, ggml_sqr(ctx, book)));
    auto* scores = ggml_mul_mat(ctx, ggml_div(ctx, book, lengths), projected);
    auto* output = ggml_argmax(ctx, scores);
    ggml_build_forward_expand(graph, output);

    auto backend = model.backend();
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), ggml_gallocr_free);
    if (!ggml_gallocr_alloc_graph(allocator.get(), graph)) throw std::runtime_error("cannot allocate semantic encoder buffers");
    const float eps = 1e-6f;
    std::vector<float> c(frames * 32), s(frames * 32), m(frames * frames);
    for (int64_t pos = 0; pos < frames; ++pos) {
        for (int i = 0; i < 32; ++i) {
            const float angle = pos / std::pow(10000.f, i / 32.f);
            c[pos * 32 + i] = std::cos(angle);
            s[pos * 32 + i] = std::sin(angle);
        }
        for (int64_t key = pos + 1; key < frames; ++key) m[pos * frames + key] = -INFINITY;
    }
    ggml_backend_tensor_set(input, mel.values.data(), 0, ggml_nbytes(input));
    ggml_backend_tensor_set(epsilon, &eps, 0, sizeof(eps));
    ggml_backend_tensor_set(cosine, c.data(), 0, ggml_nbytes(cosine));
    ggml_backend_tensor_set(sine, s.data(), 0, ggml_nbytes(sine));
    ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("semantic encoder graph failed");
    std::vector<int32_t> result(frames);
    ggml_backend_tensor_get(output, result.data(), 0, ggml_nbytes(output));
    return result;
}

std::vector<int32_t> tokenize_on(const char* path, const char* device, const acemusic::mert2::LogMelFeatures& mel) {
    auto model = detail::load_gguf_raw(path, device);
    if (model.string("acemusic.stage") != "semantic-tokenizer")
        throw std::runtime_error("expected Flash semantic tokenizer GGUF");
    return tokenize(model, mel);
}

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    if (_putenv_s(name, value) != 0)
#else
    if (setenv(name, value, 1) != 0)
#endif
        throw std::runtime_error(std::string("cannot set ") + name);
}

// Follows ACEMUSIC_DEVICE unless ACEMUSIC_TOKENIZER_DEVICE names a device. A GPU takes a
// few seconds where the CPU takes up to a minute.
std::vector<int32_t> tokenize_on_device(const char* path, const acemusic::mert2::LogMelFeatures& mel) {
    // The reference encoder computes its target IDs in full float32. The faster GPU
    // matrix paths do not, and on Vulkan they change most of the IDs. This process only
    // runs the tokenizer, so nothing else slows down.
    set_env("GGML_CUDA_TF32", "0");
    set_env("GGML_VK_DISABLE_F16", "1");
    set_env("GGML_VK_DISABLE_COOPMAT", "1");
    set_env("GGML_VK_DISABLE_COOPMAT2", "1");
    const char* device = std::getenv("ACEMUSIC_TOKENIZER_DEVICE");
    if (device && !*device) device = nullptr;
#ifdef __APPLE__
    // Metal has not been checked against the CPU's IDs.
    if (!device) device = "cpu";
#endif
    try {
        return tokenize_on(path, device, mel);
    } catch (const std::exception& error) {
        if (device && std::string(device) == "cpu") throw;
        fprintf(stderr, "[tokenizer] %s; using the CPU\n", error.what());
    }
    return tokenize_on(path, "cpu", mel);
}
}

int main(int argc, char** argv) try {
    if (argc != 4) throw std::runtime_error("usage: acemusic-encode-tokens tokenizer.gguf source.wav tokens.i32");
    int frames, channels, rate;
    const auto pcm = acemusic::read_wav_planar(argv[2], frames, channels, rate);
    if (channels > 2 || frames / double(rate) > acemusic::max_source_seconds + .04)
        throw std::runtime_error("expected a mono/stereo prefix of up to " +
                                 std::to_string(acemusic::max_source_seconds) + " seconds");
    std::vector<float> mono(frames);
    for (int i = 0; i < frames; ++i)
        mono[i] = channels == 1 ? pcm[i] : 0.5f * (pcm[i] + pcm[frames + i]);
    auto at48 = acemusic::resample_audio(mono, rate, 48000);
    at48.resize(at48.size() / 1920 * 1920);
    auto at24 = acemusic::resample_audio(at48, 48000, 24000);
    if (at24.size() < 1025) throw std::runtime_error("semantic prefix is too short");
    fit_level(at24);
    const auto mel = acemusic::mert2::log_mel_spectrogram(at24);
    const auto ids = tokenize_on_device(argv[1], mel);
    if (ids.size() != at24.size() / 960) throw std::runtime_error("unexpected semantic frame count");
    std::ofstream out(argv[3], std::ios::binary);
    if (!out.write(reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(int32_t)))
        throw std::runtime_error("could not write music IDs");
    printf("%zu Flash music tokens\n", ids.size());
    return 0;
} catch (const std::exception& error) {
    fprintf(stderr, "%s\n", error.what());
    return 1;
}
