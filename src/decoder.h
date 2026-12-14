#pragma once
#include "gguf_model.h"
#include "ggml-alloc.h"
#include <complex>
#include <algorithm>

namespace acemusic {
using Tensor = ggml_tensor *;

// Layout is [frequency, time, channel] in GGML dimension order.
struct DecoderGraph {
    ggml_context *c;
    const detail::GgufModel &model;

    Tensor snake(Tensor x, const std::string &p) {
        auto s = ggml_sin(c, ggml_mul(c, x, model.get(p+".alpha")));
        return ggml_add(c, x, ggml_mul(c, ggml_sqr(c,s), model.get(p+".inverse_beta")));
    }

    Tensor linear(Tensor x, const std::string &p) {
        return ggml_add(c, ggml_mul_mat(c, model.get(p+".weight"), x), model.get(p+".bias"));
    }

    Tensor conv(Tensor x, const std::string &p, int pf, int pt) {
        auto w = model.get(p+".weight");
        auto b = model.get(p+".bias");
        if (ggml_n_dims(w)==2) w = ggml_reshape_4d(c,w,1,1,w->ne[0],w->ne[1]);
        auto y = ggml_conv_2d(c,w,x,1,1,pf,pt,1,1);
        return ggml_add(c,y,ggml_reshape_3d(c,b,1,1,b->ne[0]));
    }

    Tensor block(Tensor x, const std::string &p, int sf, int st) {
        auto skip = conv(x,p+".projection",0,0);
        auto y = snake(conv(snake(x,p+".act"),p+".conv1",1,1),p+".act");
        if (sf > 1) {
            // Insert stride-1 zeros after each bin and frame. Flipped kernels
            // turn the transpose convolution into a regular cross-correlation.
            const auto f=y->ne[0], t=y->ne[1], n=y->ne[2];
            // Keep both CUDA pad grid dimensions below 65536.
            y = ggml_reshape_3d(c,y,1,f*t/4,n*4);
            y = ggml_pad(c,y,sf-1,0,0,0);
            y = ggml_reshape_3d(c,y,f*sf,1,t*n);
            if (st>1) y=ggml_pad(c,y,0,st-1,0,0);
            y = ggml_reshape_3d(c,y,f*sf,t*st,n);
            skip = ggml_interpolate(c,skip,f*sf,t*st,n,1,GGML_SCALE_MODE_NEAREST);
            // Even kernels need stride-1 extra samples at the left edge.
            y = ggml_pad_ext(c,y,sf-1,0,st-1,0,0,0,0,0);
        }
        return ggml_add(c,conv(y,p+".transposed_conv",std::max(1,sf/2),1),skip);
    }

    Tensor build(Tensor x) {
        const auto t=x->ne[1];
        auto y=linear(snake(x,"bottleneck_block.act"),"bottleneck_block.conv1");
        y=linear(snake(y,"bottleneck_block.act2"),"bottleneck_block.conv2");
        y=ggml_add(c,y,linear(x,"bottleneck_block.shortcut"));
        y=ggml_cont(c,ggml_permute(c,ggml_reshape_3d(c,y,8,1024,t),0,2,1,3));
        y=block(y,"pre_split_block",1,1);
        Tensor channels[2];
        for (int side=0;side<2;side++) {
            auto z=ggml_view_3d(c,y,8,t,1024,y->nb[1],y->nb[2],side*1024*y->nb[2]);
            for(int i=0;i<7;i++)
                z=block(z,"decoder_stream."+std::to_string(i),i==4?4:2,i<2?2:1);
            channels[side]=conv(z,"output_conv",3,3);
        }
        return ggml_concat(c,channels[0],channels[1],2);
    }
};

inline std::vector<float> predict(const detail::GgufModel &model,const float *data,int frames) {
    constexpr size_t nodes=2048;
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx(ggml_init({
        nodes*ggml_tensor_overhead()+ggml_graph_overhead_custom(nodes,false),nullptr,true}),ggml_free);
    auto c=ctx.get();
    if(!c) throw std::runtime_error("graph initialization failed");
    auto graph=ggml_new_graph_custom(c,nodes,false);
    auto x=ggml_new_tensor_2d(c,GGML_TYPE_F32,128,frames);
    ggml_set_input(x);
    auto result=DecoderGraph{c,model}.build(x);
    ggml_build_forward_expand(graph,result);
    auto backend=model.backend();
    std::unique_ptr<ggml_gallocr,decltype(&ggml_gallocr_free)> alloc(
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)),ggml_gallocr_free);
    if (!ggml_gallocr_alloc_graph(alloc.get(),graph)) throw std::runtime_error("graph allocation failed");
    ggml_backend_tensor_set(x,data,0,ggml_nbytes(x));
    if(ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS)
        throw std::runtime_error("decoder compute failed");
    std::vector<float> spec(ggml_nelements(result));
    ggml_backend_tensor_get(result,spec.data(),0,ggml_nbytes(result));
    return spec;
}
} // namespace acemusic
