#pragma once
#include "ggml-alloc.h"
#include "gguf_model.h"
#include <algorithm>
#include <array>
#include <numeric>

namespace acemusic {
// Common attention geometry for Flash's causal towers and bidirectional flow network.
class FlashGraph {
  protected:
    using T = ggml_tensor *;
    using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    detail::GgufModel model;
    Context cache{ggml_init({1024 * 1024, nullptr, true}), ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> storage{
        nullptr, ggml_backend_buffer_free};
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc{nullptr, ggml_gallocr_free};
    struct Visit {
        T history, state;
    };
    std::array<Visit, 32> visits;
    bool dit, flow;
    int capacity, past = 0, n = 0;
    ggml_context *c = nullptr;
    ggml_cgraph *graph = nullptr;
    T positions = nullptr;
    T causal_mask = nullptr;
    FlashGraph(const char *path, int context, bool encoders, bool denoise, const char *device = nullptr)
        : model(detail::load_gguf_raw_impl(path, detail::make_backend(device), true, denoise)), dit(encoders),
          flow(denoise), capacity(context) {
        if (model.string("acemusic.stage") != (dit ? "dit" : "lm-int8") || context < 1 || context > 32768)
            throw std::runtime_error("expected matching Flash stage and context of 1..32768");
        if (!cache)
            throw std::runtime_error("cache context failed");
        for (int i = 0; i < (flow ? 1 : dit ? 24 : 32); ++i) {
            auto matrix = [&](int a, int b) { return ggml_new_tensor_2d(cache.get(), GGML_TYPE_F32, a, b); };
            if (i % 4 == 3)
                visits[i] = {matrix(512, capacity), matrix(512, capacity)};
            else
                visits[i] = {matrix(3, 6144), ggml_new_tensor_3d(cache.get(), GGML_TYPE_F32, 128, 128, 16)};
        }
        storage.reset(ggml_backend_alloc_ctx_tensors(cache.get(), model.backend()));
        alloc.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(model.backend())));
        if (!storage || !alloc)
            throw std::runtime_error("graph allocation failed");
        ggml_backend_buffer_clear(storage.get(), 0);
    }

    T weight(const std::string &key) { return model.get(key + ".weight"); }
    T product(T weights, T x) {
        if (!flow)
            return ggml_mul_mat(c, weights, x);
        // Preserve small changes across solver evaluations. Expand one matrix
        // at a time, keeping the checkpoint resident in its storage precision.
        if (weights->type != GGML_TYPE_F32)
            weights = ggml_cast(c, weights, GGML_TYPE_F32);
        auto y = ggml_mul_mat(c, weights, x);
        ggml_prec_set_acc(y, GGML_PREC_F32);
        ggml_prec_set_src(y, GGML_PREC_F32, 1);
        return y;
    }
    T linear(T x, const std::string &key) { return product(weight(key), x); }
    T norm(T x, const std::string &key) {
        return ggml_mul(c, ggml_rms_norm(c, x, 1e-6f), ggml_scale_bias(c, weight(key), 1, 1));
    }
    void save(T value, T dest) { ggml_build_forward_expand(graph, ggml_cpy(c, value, dest)); }
    T unit(T x) {
        auto ss = ggml_sum_rows(c, ggml_sqr(c, x));
        return ggml_div(c, x, ggml_sqrt(c, ggml_scale_bias(c, ss, 1, 1e-6f)));
    }
    T delta(T x, const std::string &p, Visit &slot, T *query = nullptr) {
        auto raw = linear(x, p + "in_proj_qkv");
        auto sequence = ggml_concat(c, slot.history, ggml_cont(c, ggml_transpose(c, raw)), 0);
        if (!flow)
            save(ggml_cont(c, ggml_view_2d(c, sequence, 3, 6144, sequence->nb[1], n * sizeof(float))),
                 slot.history);
        auto kernel = ggml_cast(c, ggml_reshape_2d(c, weight(p + "conv1d"), 4, 6144), GGML_TYPE_F32);
        auto mixed = ggml_silu(c, ggml_ssm_conv(c, sequence, kernel));
        auto heads = [&](int i) {
            return ggml_view_3d(c, mixed, 128, 16, n, 128 * 4, 6144 * 4, i * 2048 * 4);
        };
        if (query)
            *query = ggml_cont(c, heads(0));
        auto a = ggml_add(c, linear(x, p + "in_proj_a"), model.get(p + "dt_bias"));
        auto decay = ggml_neg(c, ggml_mul(c, ggml_softplus(c, a), ggml_exp(c, model.get(p + "A_log"))));
        auto beta = ggml_sigmoid(c, linear(x, p + "in_proj_b"));
        auto packed = ggml_gated_delta_net(c, unit(heads(0)), unit(heads(1)), heads(2),
                                           ggml_reshape_3d(c, decay, 1, 16, n),
                                           ggml_reshape_3d(c, beta, 1, 16, n), slot.state, 1);
        if (!flow)
            save(ggml_view_1d(c, packed, 128 * 128 * 16, n * 2048 * 4), slot.state);
        auto out = ggml_view_2d(c, packed, 128, 16 * n, 128 * 4, 0);
        auto gated = ggml_mul(c, ggml_rms_norm(c, out, 1e-6f), weight(p + "norm"));
        return linear(
            ggml_mul(c, ggml_reshape_2d(c, gated, 2048, n), ggml_silu(c, linear(x, p + "in_proj_z"))),
            p + "out_proj");
    }

    T attention(T x, const std::string &p, Visit &slot, T *query = nullptr) {
        auto rotate = [&](T y, const std::string &key) {
            return ggml_rope_ext(c, norm(y, p + key), positions, nullptr, 64, GGML_ROPE_TYPE_NEOX, capacity,
                                 1e7f, 1, 0, 1, 0, 0);
        };
        auto both = linear(x, p + "q_proj");
        auto half = [&](int offset) {
            return ggml_cont(c, ggml_view_3d(c, both, 256, 8, n, 512 * 4, 4096 * 4, offset * 4));
        };
        auto q = rotate(half(0), "q_norm");
        auto k = rotate(ggml_reshape_3d(c, linear(x, p + "k_proj"), 256, 2, n), "k_norm");
        auto v = linear(x, p + "v_proj");
        // Append before reading the whole causal prefix. Each visit owns its KV.
        auto append = [&](T src, T dst) {
            save(src, ggml_view_2d(c, dst, 512, n, 512 * 4, past * 512 * 4));
            return ggml_view_3d(c, dst, 256, 2, past + n, 256 * 4, 512 * 4, 0);
        };
        if (query)
            *query = q;
        auto keys = flow ? k : append(k, slot.history);
        auto values = flow ? ggml_reshape_3d(c, v, 256, 2, n) : append(v, slot.state);
        auto scores = product(ggml_permute(c, keys, 0, 2, 1, 3), ggml_permute(c, q, 0, 2, 1, 3));
        scores = ggml_scale(c, scores, 1.f / 16);
        scores = flow || !causal_mask ? ggml_soft_max(c, scores)
                                      : ggml_soft_max_ext(c, scores, causal_mask, 1.f, 0.f);
        auto attended = product(ggml_cont(c, ggml_permute(c, values, 1, 2, 0, 3)), scores);
        auto merged = ggml_cont_2d(c, ggml_permute(c, attended, 0, 2, 1, 3), 2048, n);
        return linear(ggml_mul(c, merged, ggml_sigmoid(c, ggml_reshape_2d(c, half(256), 2048, n))),
                      p + "o_proj");
    }
};
} // namespace acemusic
