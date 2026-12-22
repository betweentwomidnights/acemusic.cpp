#pragma once
#include "gguf_model.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <functional>

namespace acemusic {
using Tensor = ggml_tensor *;

constexpr int decoder_blocks = 7;   // per stereo side, after the pre-split block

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

// The decoder's weights, rearranged once at load for time-major activations [time, frequency,
// channel]. Only these copies live on the device; the checkpoint stays in host memory.
//  - Kernels are [time, frequency, in, out].
//  - A transposed convolution is one plain convolution with an output channel per phase.
//  - Snake factors, one per frequency bin, repeat over the channels, so that a snake is the
//    [time, rows] pattern every GPU backend fuses into one kernel.
//  - The output kernel is cut into groups of rows (see DecoderGraph::output_conv).
class DecoderWeights {
public:
    static constexpr int output_rows = 2;

    DecoderWeights(const detail::GgufModel &model, ggml_backend_t backend) : model_(model) {
        // The fused Vulkan snake dispatches one workgroup per row, and devices stop at 65535.
        const auto reg=ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        if (reg && std::string(ggml_backend_reg_name(reg))=="Vulkan") snake_rows_=65535;
        for (const char *name : {"bottleneck_block.act.alpha","bottleneck_block.act.inverse_beta",
                                 "bottleneck_block.act2.alpha","bottleneck_block.act2.inverse_beta",
                                 "bottleneck_block.conv1.weight","bottleneck_block.conv1.bias",
                                 "bottleneck_block.conv2.weight","bottleneck_block.conv2.bias",
                                 "bottleneck_block.shortcut.weight","bottleneck_block.shortcut.bias"}) {
            auto w=model.get(name);
            plan(name,w,{w->ne[0],w->ne[1],w->ne[2],w->ne[3]},
                 [](int64_t i0,int64_t i1,int64_t i2,int64_t i3,int64_t (&at)[4]) { at[0]=i0; at[1]=i1; at[2]=i2; at[3]=i3; });
        }
        plan_block("pre_split_block",1,1);
        for (int i=0;i<decoder_blocks;i++)
            plan_block("decoder_stream."+std::to_string(i),stream_freq_stride(i),stream_time_stride(i));
        auto w=kernel("output_conv",7,7);
        for (int64_t row=0;row<w->ne[0];row+=output_rows)
            plan("output_conv.rows."+std::to_string(row),w,
                 {w->ne[1],std::min<int64_t>(output_rows,w->ne[0]-row),w->ne[2],w->ne[3]},
                 [=](int64_t i0,int64_t i1,int64_t i2,int64_t i3,int64_t (&at)[4]) { at[0]=row+i1; at[1]=i0; at[2]=i2; at[3]=i3; });
        plan_bias("output_conv.bias",model.get("output_conv.bias"));
        upload(backend);
    }
    ~DecoderWeights() { if (buffer_) ggml_backend_buffer_free(buffer_); if (ctx_) ggml_free(ctx_); }
    DecoderWeights(const DecoderWeights&)=delete;
    DecoderWeights& operator=(const DecoderWeights&)=delete;

    ggml_tensor *get(const std::string &n) const {
        auto found=tensors_.find(n);
        if (found==tensors_.end()) throw std::runtime_error("missing prepared decoder tensor: "+n);
        return found->second;
    }

private:
    using Index=std::function<void(int64_t,int64_t,int64_t,int64_t,int64_t (&)[4])>;
    struct Job { std::string name; ggml_tensor *source, *addend; std::array<int64_t,4> ne; Index index; };

    void plan(const std::string &n,ggml_tensor *source,std::array<int64_t,4> ne,Index index,ggml_tensor *addend=nullptr) {
        jobs_.push_back({n,source,addend,ne,std::move(index)});
    }

    // A stored kernel [frequency, time, in, out] of the expected size. The overlap between
    // decoder windows and the phase layout below both follow from these sizes.
    ggml_tensor *kernel(const std::string &layer,int64_t freq,int64_t time) const {
        auto w=model_.get(layer+".weight");
        if (w->ne[0]!=freq || w->ne[1]!=time) throw std::runtime_error("unexpected decoder kernel shape: "+layer);
        return w;
    }

    void plan_bias(const std::string &n,ggml_tensor *b,ggml_tensor *addend=nullptr) {
        plan(n,b,{1,1,b->ne[0],1},[](int64_t,int64_t,int64_t i2,int64_t,int64_t (&at)[4]) { at[0]=i2; at[1]=at[2]=at[3]=0; },addend);
    }

    void plan_block(const std::string &p,int sf,int st) {
        auto conv=kernel(p+".conv1",3,3);
        plan(p+".conv1.weight",conv,{3,3,conv->ne[2],conv->ne[3]},
             [](int64_t i0,int64_t i1,int64_t i2,int64_t i3,int64_t (&at)[4]) { at[0]=i1; at[1]=i0; at[2]=i2; at[3]=i3; });
        plan_bias(p+".conv1.bias",model_.get(p+".conv1.bias"));
        for (const char *factor : {"alpha","inverse_beta"}) for (int side=0;side<2;side++) {
            auto s=model_.get(p+".act."+factor);
            const int64_t bins=s->ne[0];
            int64_t channels=conv->ne[2+side];   // a power of two
            while (bins*channels>snake_rows_) channels/=2;
            plan(p+(side ? ".act_out." : ".act_in.")+factor,s,{1,bins*channels,1,1},
                 [=](int64_t,int64_t i1,int64_t,int64_t,int64_t (&at)[4]) { at[0]=i1%bins; at[1]=at[2]=at[3]=0; });
        }
        // Output r + s*i of an axis with stride s is phase r of input step i. Phases in the
        // first half of a step read inputs i-1 and i, the others i and i+1. One convolution with
        // two taps and one zero of padding computes both: they are its outputs i and i+1.
        const int64_t kf=std::max(3,2*sf), kt=std::max(3,2*st);
        auto up=kernel(p+".transposed_conv",kf,kt);
        const int64_t phases=sf*st, taps_f=kf/sf, taps_t=kt/st;
        plan(p+".transposed_conv.weight",up,{taps_t,taps_f,up->ne[2],phases*up->ne[3]},
             [=](int64_t i0,int64_t i1,int64_t i2,int64_t i3,int64_t (&at)[4]) {
                 const int rt=int(i3%st), rf=int(i3/st%sf);
                 at[0]=phase(kf,sf,std::max(1,sf/2),rf).first_tap+sf*i1;
                 at[1]=phase(kt,st,1,rt).first_tap+st*i0;
                 at[2]=i2; at[3]=i3/phases; });
        // The skip path and the transposed convolution are added, so their biases are too.
        auto skip=model_.get(p+".projection.weight");
        plan(p+".projection.weight",skip,{1,1,skip->ne[0],skip->ne[1]},
             [](int64_t,int64_t,int64_t i2,int64_t i3,int64_t (&at)[4]) { at[0]=i2; at[1]=i3; at[2]=at[3]=0; });
        plan_bias(p+".projection.bias",model_.get(p+".projection.bias"),model_.get(p+".transposed_conv.bias"));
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
        ggml_backend_buffer_set_usage(buffer_,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (auto &job:jobs_) {
            auto src=job.source, dst=tensors_[job.name];
            if (ggml_is_quantized(src->type)) throw std::runtime_error("quantized decoder weights are not supported");
            if (job.addend && (src->type!=GGML_TYPE_F32 || job.addend->type!=GGML_TYPE_F32))
                throw std::runtime_error("unexpected decoder bias type");
            const auto *bytes=static_cast<const uint8_t*>(src->data);
            const size_t es=ggml_element_size(src);
            std::vector<uint8_t> out(ggml_nbytes(dst));
            const auto from=[&](int64_t i0,int64_t i1,int64_t i2,int64_t i3) {
                int64_t at[4];
                job.index(i0,i1,i2,i3,at);
                return at[0]*src->nb[0]+at[1]*src->nb[1]+at[2]*src->nb[2]+at[3]*src->nb[3];
            };
            // Input channels, dimension 2, are evenly spaced in every source.
            for (int64_t i3=0;i3<job.ne[3];i3++) for (int64_t i1=0;i1<job.ne[1];i1++) for (int64_t i0=0;i0<job.ne[0];i0++) {
                const size_t first=from(i0,i1,0,i3), step=job.ne[2]>1 ? from(i0,i1,1,i3)-first : 0;
                auto *to=out.data()+i0*dst->nb[0]+i1*dst->nb[1]+i3*dst->nb[3];
                if (es==2) for (int64_t i2=0;i2<job.ne[2];i2++) std::memcpy(to+i2*dst->nb[2],bytes+first+i2*step,2);
                else for (int64_t i2=0;i2<job.ne[2];i2++) std::memcpy(to+i2*dst->nb[2],bytes+first+i2*step,es);
            }
            if (job.addend) {
                auto *sum=reinterpret_cast<float*>(out.data());
                const auto *more=static_cast<const float*>(job.addend->data);
                for (int64_t i=0;i<ggml_nelements(dst);i++) sum[i]+=more[i];
            }
            ggml_backend_tensor_set(dst,out.data(),0,out.size());
        }
        jobs_.clear();
    }

    const detail::GgufModel &model_;
    int64_t snake_rows_=INT64_MAX;
    std::vector<Job> jobs_;
    ggml_context *ctx_=nullptr;
    ggml_backend_buffer_t buffer_=nullptr;
    std::map<std::string,ggml_tensor*> tensors_;
};

// Activations are [time, frequency, channel] in GGML dimension order. That layout, the fused
// snake and reading interleaved phases through a view follow the decoder of
// ServeurpersoCom/acemusic.cpp (MIT, see NOTICE).
struct DecoderGraph {
    ggml_context *c;
    const DecoderWeights &w;

    // mul, sin, sqr, mul, add over two dimensions is the pattern the backends fuse. The
    // factors cover as many channels as one fused snake can take.
    Tensor snake(Tensor x, const std::string &p) {
        auto alpha=w.get(p+"alpha"), inverse_beta=w.get(p+"inverse_beta");
        const int64_t rows=alpha->ne[1], channels=rows/x->ne[1];
        Tensor y = nullptr;
        for (int64_t at=0; at<x->ne[2]; at+=channels) {
            auto part = ggml_view_2d(c, x, x->ne[0], rows, x->nb[1], at*x->nb[2]);
            auto s = ggml_sqr(c, ggml_sin(c, ggml_mul(c, part, alpha)));
            part = ggml_add(c, part, ggml_mul(c, s, inverse_beta));
            part = ggml_reshape_3d(c, part, x->ne[0], x->ne[1], channels);
            y = y ? ggml_concat(c, y, part, 2) : part;
        }
        return y;
    }

    Tensor linear(Tensor x, const std::string &p) {
        return ggml_add(c, ggml_mul_mat(c, w.get(p+".weight"), x), w.get(p+".bias"));
    }

    // Direct convolutions build no im2col matrix, which was most of the workspace.
    Tensor conv(Tensor x, const std::string &p, int pt, int pf) {
        return ggml_conv_2d_direct(c, w.get(p+".weight"), x, 1, 1, pt, pf, 1, 1);
    }

    Tensor block(Tensor x, const std::string &p, int sf, int st) {
        auto skip = ggml_add(c, conv(x,p+".projection",0,0), w.get(p+".projection.bias"));
        auto y = ggml_add(c, conv(snake(x,p+".act_in."),p+".conv1",1,1), w.get(p+".conv1.bias"));
        y = conv(snake(y,p+".act_out."),p+".transposed_conv",1,1);
        if (sf == 1 && st == 1) return ggml_add(c, y, skip);

        // Channel rt + st*(rf + sf*o) of y holds phases rt and rf of output channel o. Phases in
        // the second half of a step sit one position further along their axis, so stepping from
        // one phase to the next can step one position too, and a view reads them interleaved.
        const int64_t f=x->ne[1], cout=skip->ne[2];
        int64_t t=x->ne[0];
        if (st == 2) {
            const int64_t rows=y->ne[1], maps=y->ne[2]/2;
            y = ggml_view_4d(c, y, t,2,rows,maps, y->nb[0]+y->nb[2], y->nb[1], 2*y->nb[2], 0);
            t *= 2;
            y = ggml_reshape_3d(c, ggml_cont(c, ggml_permute(c,y,1,0,2,3)), t, rows, maps);
            skip = ggml_interpolate(c, skip, t, f, cout, 1, GGML_SCALE_MODE_NEAREST);
        }
        // Each input row of the skip path covers sf output rows, which the add broadcasts.
        skip = ggml_reshape_4d(c, skip, t,1,f,cout);
        if (sf == 2) {
            y = ggml_add(c, ggml_view_4d(c, y, t,2,f,cout, y->nb[1]+y->nb[2], y->nb[1], 2*y->nb[2], 0), skip);
        } else {
            auto half = [&](int h) {
                return ggml_add(c, ggml_view_4d(c, y, t,2,f,cout, y->nb[2], y->nb[1], 4*y->nb[2],
                                                h*(y->nb[1]+2*y->nb[2])), skip);
            };
            auto low = half(0);
            y = ggml_concat(c, low, half(1), 1);
        }
        return ggml_reshape_3d(c, y, t, sf*f, cout);
    }

    // The 7x7 kernel sums 6272 products per value. Vulkan accumulates in FP16, so sum it in
    // groups of two rows and add the groups in FP32. Short kernels also get its fastest shader.
    Tensor output_conv(Tensor x) {
        const int64_t t=x->ne[0], f=x->ne[1];
        auto in = ggml_pad_ext(c, x, 0,0, 3,3, 0,0, 0,0);
        Tensor sum = nullptr;
        for (int row=0; row<7; row+=DecoderWeights::output_rows) {
            auto y = ggml_conv_2d_direct(c, w.get("output_conv.rows."+std::to_string(row)), in, 1,1, 3,0, 1,1);
            y = ggml_view_3d(c, y, t, f, y->ne[2], y->nb[1], y->nb[2], row*y->nb[1]);
            sum = sum ? ggml_add(c, sum, y) : y;
        }
        return ggml_add(c, sum, w.get("output_conv.bias"));
    }

    // [128, frames] latents to [2048 bins, 4*frames, left re, left im, right re, right im].
    Tensor build(Tensor x) {
        const auto t=x->ne[1];
        auto act = [&](Tensor h, const std::string &p) {
            auto s = ggml_sqr(c, ggml_sin(c, ggml_mul(c, h, w.get(p+".alpha"))));
            return ggml_add(c, h, ggml_mul(c, s, w.get(p+".inverse_beta")));
        };
        auto y=linear(act(x,"bottleneck_block.act"),"bottleneck_block.conv1");
        y=linear(act(y,"bottleneck_block.act2"),"bottleneck_block.conv2");
        y=ggml_add(c,y,linear(x,"bottleneck_block.shortcut"));
        y=ggml_reshape_3d(c,ggml_cont(c,ggml_transpose(c,y)),t,8,1024);
        y=block(y,"pre_split_block",1,1);
        Tensor sides[2];
        for (int side=0;side<2;side++) {
            auto z=ggml_view_3d(c,y,t,8,1024,y->nb[1],y->nb[2],side*1024*y->nb[2]);
            for(int i=0;i<decoder_blocks;i++)
                z=block(z,"decoder_stream."+std::to_string(i),stream_freq_stride(i),stream_time_stride(i));
            sides[side]=output_conv(z);
        }
        return ggml_cont(c,ggml_permute(c,ggml_concat(c,sides[0],sides[1],2),1,0,2,3));
    }
};

// Latent frames a sample can depend on beyond its own, on either side. Walks back from the
// synthesis window through every kernel; DecoderWeights checks the kernel sizes assumed here.
inline int decoder_context() {
    const auto floor_div=[](int a,int b) { return a>=0 ? a/b : -((b-1-a)/b); };
    // Spectral frames whose 4096-sample Hann window, nonzero within 2047 samples of its center,
    // touches the first sample of frame 0 or the last sample before frame 0.
    int first=-(2047/480), last=(2047-1)/480;
    first-=3; last+=3;                                   // output convolution
    for (int i=decoder_blocks-1;i>=0;i--) {
        const int st=stream_time_stride(i);
        const auto reads=[&](int u) { return phase(std::max(3,2*st),st,1,u-st*floor_div(u,st)); };
        first=floor_div(first,st)-int(reads(first).left);
        last=floor_div(last,st)+int(reads(last).right);
        first--; last++;                                 // conv1
    }
    first-=2; last+=2;                                   // pre-split block
    return std::max(-first,last+1);
}

// Decodes windows of latent frames. Windows of one length share a graph and its allocation.
class Decoder {
public:
    // Every window carries this many frames of context, half on each edge. That is the
    // decoder's receptive field, so window length does not change the output.
    static int overlap() { return 2*decoder_context(); }

    explicit Decoder(const std::string &path) : backend_(detail::make_backend(),ggml_backend_free) {
        // Only the rearranged weights go to the device.
        const auto model=detail::load_gguf_raw_impl(path.c_str(),detail::make_backend("cpu",0,false),true);
        if(model.string("acemusic.stage")!="decoder") throw std::runtime_error("expected decoder GGUF");
        weights_=std::make_unique<DecoderWeights>(model,backend_.get());
    }

    // Longest window, in steps of 16 frames from 48 to 128, whose workspace fits in a quarter
    // of the device's free memory. Longer windows repeat less of the overlap. The workspace
    // grows linearly with frames, so one measurement sizes them all.
    int window() {
        constexpr int base=48, longest=128;
        size_t free=0, total=0;
        ggml_backend_dev_memory(ggml_backend_get_device(backend_.get()),&free,&total);
        Graph g(*weights_,base);
        auto alloc=std::unique_ptr<ggml_gallocr,decltype(&ggml_gallocr_free)>(
            ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_.get())),ggml_gallocr_free);
        size_t bytes=0;
        ggml_gallocr_reserve_n_size(alloc.get(),g.graph,nullptr,nullptr,&bytes);
        if (!bytes || !free) return base;
        const double frames=double(free)/4/(double(bytes)/base);
        return std::clamp(int(frames)/16*16,base,longest);
    }

    std::vector<float> predict(const float *data,int frames) {
        if (!graph_ || graph_->frames!=frames) {
            alloc_.reset();
            graph_=std::make_unique<Graph>(*weights_,frames);
            alloc_.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_.get())));
            if (!ggml_gallocr_alloc_graph(alloc_.get(),graph_->graph)) throw std::runtime_error("graph allocation failed");
        }
        auto &g=*graph_;
        ggml_backend_tensor_set(g.input,data,0,ggml_nbytes(g.input));
        if(ggml_backend_graph_compute(backend_.get(),g.graph)!=GGML_STATUS_SUCCESS)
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

        Graph(const DecoderWeights &weights,int n) : frames(n) {
            constexpr size_t nodes=4096;
            ctx.reset(ggml_init({nodes*ggml_tensor_overhead()+ggml_graph_overhead_custom(nodes,false),nullptr,true}));
            auto c=ctx.get();
            if(!c) throw std::runtime_error("graph initialization failed");
            graph=ggml_new_graph_custom(c,nodes,false);
            input=ggml_new_tensor_2d(c,GGML_TYPE_F32,128,n);
            ggml_set_input(input);
            result=DecoderGraph{c,weights}.build(input);
            ggml_set_output(result);
            ggml_build_forward_expand(graph,result);
        }
    };

    std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)> backend_;
    std::unique_ptr<DecoderWeights> weights_;
    std::unique_ptr<Graph> graph_;
    std::unique_ptr<ggml_gallocr,decltype(&ggml_gallocr_free)> alloc_{nullptr,ggml_gallocr_free};
};
} // namespace acemusic
