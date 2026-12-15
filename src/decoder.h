#pragma once
#include "gguf_model.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <array>
#include <complex>
#include <cstring>
#include <functional>

namespace acemusic {
using Tensor = ggml_tensor *;

// Upsampling of decoder_stream block i: frequency and time strides.
inline int stream_freq_stride(int i) { return i==4 ? 4 : 2; }
inline int stream_time_stride(int i) { return i<2 ? 2 : 1; }

// One axis of a strided transposed convolution, written as the stored (flipped) kernel
// correlated with the input after inserting stride-1 zeros after each sample, padding
// stride-1 zeros on the left and `pad` on both sides. Output phase r of each input step only
// meets taps first_tap, first_tap+stride, ... and reads the input from offset -left, so it is
// an ordinary correlation with those taps and no zero products.
struct Phase { int64_t first_tap, taps, left, right; };
inline Phase phase(int64_t kernel, int stride, int pad, int r) {
    const int64_t a0 = ((pad + stride - 1 - r) % stride + stride) % stride;
    const int64_t taps = (kernel - a0 + stride - 1) / stride;
    const int64_t d = (a0 + r - pad - stride + 1) / stride;   // exact
    return {a0, taps, -d, d + taps - 1};
}

// Kernels rearranged once at load instead of on every window: one sub-kernel per output phase
// of each transposed convolution, and the output convolution as one 1x1 projection per tap.
class DecoderWeights {
public:
    explicit DecoderWeights(const detail::GgufModel &model) {
        for (int i=0;i<7;i++) {
            const std::string p="decoder_stream."+std::to_string(i)+".transposed_conv";
            const int sf=stream_freq_stride(i), st=stream_time_stride(i);
            auto w=model.get(p+".weight");
            if (w->ne[0]%sf || w->ne[1]%st) throw std::runtime_error("unexpected transposed kernel shape");
            for (int rt=0;rt<st;rt++) for (int rf=0;rf<sf;rf++) {
                const auto pf=phase(w->ne[0],sf,std::max(1,sf/2),rf), pt=phase(w->ne[1],st,1,rt);
                plan(name(p,rf,rt),w,{pf.taps,pt.taps,w->ne[2],w->ne[3]},
                     [=](int64_t i0,int64_t i1,int64_t i2,int64_t i3,int64_t (&src)[4]) {
                         src[0]=pf.first_tap+sf*i0; src[1]=pt.first_tap+st*i1; src[2]=i2; src[3]=i3; });
            }
        }
        auto w=model.get("output_conv.weight");   // [kw, kh, cin, cout]
        const int64_t kw=w->ne[0], kh=w->ne[1];
        plan("output_conv.taps",w,{1,1,w->ne[2],kw*kh*w->ne[3]},
             [=](int64_t,int64_t,int64_t i2,int64_t i3,int64_t (&src)[4]) {
                 src[0]=i3%kw; src[1]=i3/kw%kh; src[2]=i2; src[3]=i3/(kw*kh); });
        upload(model.backend());
    }
    ~DecoderWeights() { if (buffer_) ggml_backend_buffer_free(buffer_); if (ctx_) ggml_free(ctx_); }
    DecoderWeights(const DecoderWeights&)=delete;
    DecoderWeights& operator=(const DecoderWeights&)=delete;

    static std::string name(const std::string &p,int rf,int rt) {
        return p+".phase."+std::to_string(rf)+"."+std::to_string(rt);
    }
    ggml_tensor *get(const std::string &n) const {
        auto found=tensors_.find(n);
        if (found==tensors_.end()) throw std::runtime_error("missing prepared decoder tensor: "+n);
        return found->second;
    }

private:
    using Index=std::function<void(int64_t,int64_t,int64_t,int64_t,int64_t (&)[4])>;
    struct Job { std::string name; ggml_tensor *source; std::array<int64_t,4> ne; Index index; };

    void plan(const std::string &n,ggml_tensor *source,std::array<int64_t,4> ne,Index index) {
        jobs_.push_back({n,source,ne,std::move(index)});
    }

    void upload(ggml_backend_t backend) {
        ctx_=ggml_init({jobs_.size()*ggml_tensor_overhead(),nullptr,true});
        if (!ctx_) throw std::runtime_error("decoder weight context failed");
        for (auto &job:jobs_) {
            auto t=ggml_new_tensor_4d(ctx_,job.source->type,job.ne[0],job.ne[1],job.ne[2],job.ne[3]);
            ggml_set_name(t,job.name.c_str());
            tensors_[job.name]=t;
        }
        buffer_=ggml_backend_alloc_ctx_tensors(ctx_,backend);
        if (!buffer_) throw std::runtime_error("decoder weight allocation failed");
        std::map<ggml_tensor*,std::vector<uint8_t>> sources;
        for (auto &job:jobs_) {
            auto src=job.source;
            if (ggml_is_quantized(src->type)) throw std::runtime_error("quantized decoder kernels are not supported");
            auto &bytes=sources[src];
            if (bytes.empty()) { bytes.resize(ggml_nbytes(src)); ggml_backend_tensor_get(src,bytes.data(),0,bytes.size()); }
            auto dst=tensors_[job.name];
            const size_t es=ggml_element_size(src);
            std::vector<uint8_t> out(ggml_nbytes(dst));
            int64_t at[4];
            for (int64_t i3=0;i3<job.ne[3];i3++) for (int64_t i2=0;i2<job.ne[2];i2++)
            for (int64_t i1=0;i1<job.ne[1];i1++) for (int64_t i0=0;i0<job.ne[0];i0++) {
                job.index(i0,i1,i2,i3,at);
                std::memcpy(out.data()+i0*dst->nb[0]+i1*dst->nb[1]+i2*dst->nb[2]+i3*dst->nb[3],
                            bytes.data()+at[0]*src->nb[0]+at[1]*src->nb[1]+at[2]*src->nb[2]+at[3]*src->nb[3],es);
            }
            ggml_backend_tensor_set(dst,out.data(),0,out.size());
        }
        jobs_.clear();
    }

    std::vector<Job> jobs_;
    ggml_context *ctx_=nullptr;
    ggml_backend_buffer_t buffer_=nullptr;
    std::map<std::string,ggml_tensor*> tensors_;
};

// Layout is [frequency, time, channel] in GGML dimension order.
struct DecoderGraph {
    ggml_context *c;
    const detail::GgufModel &model;
    const DecoderWeights &prepared;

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
            const auto f=y->ne[0], t=y->ne[1], n=y->ne[2];
            skip = ggml_interpolate(c,skip,f*sf,t*st,n,1,GGML_SCALE_MODE_NEAREST);
            return ggml_add(c,upsample(y,p+".transposed_conv",sf,st,std::max(1,sf/2),1),skip);
        }
        return ggml_add(c,conv(y,p+".transposed_conv",1,1),skip);
    }

    // Polyphase transposed convolution: compute every output phase from the input directly and
    // interleave them. Same products as correlating the zero-inserted input, minus the zeros,
    // which were half to three quarters of the decoder's arithmetic.
    Tensor upsample(Tensor x, const std::string &p, int sf, int st, int pf, int pt) {
        auto w = model.get(p+".weight");   // [kw, kh, cin, cout]
        auto b = model.get(p+".bias");
        const int64_t kw=w->ne[0], kh=w->ne[1], cout=w->ne[3];
        const int64_t f=x->ne[0], t=x->ne[1];
        Tensor rows = nullptr;
        for (int rt=0; rt<st; ++rt) {
            const auto pt_r = phase(kh,st,pt,rt);
            Tensor cols = nullptr;
            for (int rf=0; rf<sf; ++rf) {
                const auto pf_r = phase(kw,sf,pf,rf);
                auto k = prepared.get(DecoderWeights::name(p,rf,rt));
                auto in = ggml_pad_ext(c,x,pf_r.left,pf_r.right,pt_r.left,pt_r.right,0,0,0,0);
                auto out = ggml_reshape_4d(c,ggml_conv_2d(c,k,in,1,1,0,0,1,1),f,t,cout,1);
                // Stack phases as whole blocks, then interleave once below.
                cols = cols ? ggml_concat(c,cols,out,3) : out;   // [f, t, cout, sf]
            }
            if (sf > 1) cols = ggml_cont(c,ggml_permute(c,cols,1,2,3,0)); // [sf, f, t, cout]
            cols = ggml_reshape_4d(c,cols,sf*f,t,cout,1);
            rows = rows ? ggml_concat(c,rows,cols,3) : cols;     // [sf*f, t, cout, st]
        }
        if (st > 1) rows = ggml_cont(c,ggml_permute(c,rows,0,2,3,1)); // [sf*f, st, t, cout]
        rows = ggml_reshape_3d(c,rows,sf*f,st*t,cout);
        return ggml_add(c,rows,ggml_reshape_3d(c,b,1,1,b->ne[0]));
    }

    // The final 7x7 convolution has two output channels, so im2col would materialize 6272 values
    // per position to produce two. Project every tap at once with a 1x1 convolution instead, then
    // add the 49 shifted tap planes. Same arithmetic, about 3 MiB per latent frame instead of 98.
    Tensor output_conv(Tensor x) {
        auto w = model.get("output_conv.weight");   // [kw, kh, cin, cout]
        auto b = model.get("output_conv.bias");
        const int64_t kw = w->ne[0], kh = w->ne[1], cout = w->ne[3];
        const int64_t pf = kw / 2, pt = kh / 2;
        // Output channel i + kw*(j + kh*o) of the projection is tap (i, j) of output o.
        auto taps = prepared.get("output_conv.taps");
        auto y = ggml_conv_2d(c, taps, x, 1, 1, 0, 0, 1, 1);  // [f, t, kw*kh*cout]
        const int64_t f = y->ne[0], t = y->ne[1];
        y = ggml_pad_ext(c, y, pf, pf, pt, pt, 0, 0, 0, 0);
        Tensor channels = nullptr;
        for (int64_t o = 0; o < cout; ++o) {
            Tensor sum = nullptr;
            for (int64_t j = 0; j < kh; ++j) {
                for (int64_t i = 0; i < kw; ++i) {
                    const int64_t plane = i + kw * (j + kh * o);
                    auto tap = ggml_view_2d(c, y, f, t, y->nb[1],
                                            i * y->nb[0] + j * y->nb[1] + plane * y->nb[2]);
                    sum = sum ? ggml_add(c, sum, tap) : ggml_cont(c, tap);
                }
            }
            sum = ggml_reshape_3d(c, sum, f, t, 1);
            channels = channels ? ggml_concat(c, channels, sum, 2) : sum;
        }
        return ggml_add(c, channels, ggml_reshape_3d(c, b, 1, 1, b->ne[0]));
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
                z=block(z,"decoder_stream."+std::to_string(i),stream_freq_stride(i),stream_time_stride(i));
            channels[side]=output_conv(z);
        }
        return ggml_concat(c,channels[0],channels[1],2);
    }
};

// Decodes windows of latent frames. Windows of one length share a graph and its allocation.
class Decoder {
public:
    // Every window carries this many frames of context, half on each edge. The decoder's
    // receptive field fits inside it, so window length does not change the output.
    static constexpr int overlap=32;

    explicit Decoder(const detail::GgufModel &model) : model_(model), weights_(model) {}

    // Longest window, in steps of 16 frames from 48 to 128, whose workspace fits in a quarter
    // of the device's free memory. An 8 GiB GPU stays at 48; longer windows repeat less of the
    // overlap. The workspace grows linearly with frames, so one measurement sizes them all.
    int window() {
        constexpr int base=48, longest=128;
        size_t free=0, total=0;
        ggml_backend_dev_memory(ggml_backend_get_device(model_.backend()),&free,&total);
        Graph g(model_,weights_,base);
        auto alloc=std::unique_ptr<ggml_gallocr,decltype(&ggml_gallocr_free)>(
            ggml_gallocr_new(ggml_backend_get_default_buffer_type(model_.backend())),ggml_gallocr_free);
        size_t bytes=0;
        ggml_gallocr_reserve_n_size(alloc.get(),g.graph,nullptr,nullptr,&bytes);
        if (!bytes || !free) return base;
        const double frames=double(free)/4/(double(bytes)/base);
        return std::clamp(int(frames)/16*16,base,longest);
    }

    std::vector<float> predict(const float *data,int frames) {
        if (!graph_ || graph_->frames!=frames) {
            alloc_.reset();
            graph_=std::make_unique<Graph>(model_,weights_,frames);
            alloc_.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(model_.backend())));
            if (!ggml_gallocr_alloc_graph(alloc_.get(),graph_->graph)) throw std::runtime_error("graph allocation failed");
        }
        auto &g=*graph_;
        ggml_backend_tensor_set(g.input,data,0,ggml_nbytes(g.input));
        if(ggml_backend_graph_compute(model_.backend(),g.graph)!=GGML_STATUS_SUCCESS)
            throw std::runtime_error("decoder compute failed");
        std::vector<float> spec(ggml_nelements(g.result));
        ggml_backend_tensor_get(g.result,spec.data(),0,ggml_nbytes(g.result));
        return spec;
    }

private:
    struct Graph {
        std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx{nullptr,ggml_free};
        ggml_cgraph *graph=nullptr;
        ggml_tensor *input=nullptr, *result=nullptr;
        int frames=0;

        Graph(const detail::GgufModel &model,const DecoderWeights &weights,int n) : frames(n) {
            constexpr size_t nodes=4096;
            ctx.reset(ggml_init({nodes*ggml_tensor_overhead()+ggml_graph_overhead_custom(nodes,false),nullptr,true}));
            auto c=ctx.get();
            if(!c) throw std::runtime_error("graph initialization failed");
            graph=ggml_new_graph_custom(c,nodes,false);
            input=ggml_new_tensor_2d(c,GGML_TYPE_F32,128,n);
            ggml_set_input(input);
            result=DecoderGraph{c,model,weights}.build(input);
            ggml_set_output(result);
            ggml_build_forward_expand(graph,result);
        }
    };

    const detail::GgufModel &model_;
    DecoderWeights weights_;
    std::unique_ptr<Graph> graph_;
    std::unique_ptr<ggml_gallocr,decltype(&ggml_gallocr_free)> alloc_{nullptr,ggml_gallocr_free};
};
} // namespace acemusic
