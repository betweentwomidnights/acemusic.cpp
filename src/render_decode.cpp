#include "decoder.h"
#include "render.h"
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <future>
#include <utility>

namespace acemusic {
namespace {
// Centered, periodic Hann synthesis of a stereo pair. The model omits Nyquist.
class Synthesis {
public:
    static constexpr int size=4096, hop=480, bins=size/2;

    Synthesis() : window_(size), twiddle_(size/2), swap_(size) {
        const double tau=2*std::acos(-1.);
        for (int i=0;i<size;i++) window_[i]=.5-.5*std::cos(tau*i/size);
        for (int i=0;i<size/2;i++) twiddle_[i]={std::cos(tau*i/size),std::sin(tau*i/size)};
        for (int i=1,j=0;i<size;i++) {
            int bit=size/2;
            while (j&bit) { j^=bit; bit>>=1; }
            j^=bit;
            swap_[i]=j;
        }
    }

    // spec holds [bins] per frame for left re, left im, right re and right im in turn. Writes
    // samples [from, to) of the frames*hop the spectrum covers to left and right.
    void operator()(const float *spec,int frames,int from,int to,float *left,float *right) const {
        std::vector<Complex> sum(to-from), a(size);
        std::vector<double> norm(to-from);
        const float *part[4];
        for (int t=0;t<frames;t++) {
            const int start=t*hop-size/2, lo=std::max(from,start), hi=std::min(to,start+size);
            if (lo>=hi) continue;
            // Both outputs are real, so one transform of left + i*right yields the pair.
            for (int p=0;p<4;p++) part[p]=spec+size_t(p*frames+t)*bins;
            // The constant bin of a real signal is real.
            a[0]={part[0][0],part[2][0]};
            a[bins]={0,0};
            for (int k=1;k<bins;k++) {
                const double lr=part[0][k], li=part[1][k], rr=part[2][k], ri=part[3][k];
                a[k]={lr-ri,li+rr};
                a[size-k]={lr+ri,rr-li};
            }
            transform(a.data());
            for (int j=lo;j<hi;j++) {
                const double w=window_[j-start];
                sum[j-from].re+=w*a[j-start].re/size;
                sum[j-from].im+=w*a[j-start].im/size;
                norm[j-from]+=w*w;
            }
        }
        for (int i=0;i<to-from;i++) {
            left[i]=float(sum[i].re/norm[i]);
            right[i]=float(sum[i].im/norm[i]);
        }
    }

private:
    struct Complex { double re, im; };

    void transform(Complex *a) const {
        for (int i=1;i<size;i++) if (i<swap_[i]) std::swap(a[i],a[swap_[i]]);
        for (int half=1;half<size;half*=2) {
            const int step=size/2/half;
            for (int i=0;i<size;i+=2*half) for (int k=0;k<half;k++) {
                const auto w=twiddle_[k*step], y=a[i+k+half], x=a[i+k];
                const Complex v{w.re*y.re-w.im*y.im,w.re*y.im+w.im*y.re};
                a[i+k]={x.re+v.re,x.im+v.im};
                a[i+k+half]={x.re-v.re,x.im-v.im};
            }
        }
    }

    std::vector<double> window_;
    std::vector<Complex> twiddle_;
    std::vector<int> swap_;
};
}
}

std::vector<float> acemusic::decode_pcm(const std::string& path, const std::vector<float>& data,
                                       const StageProgress& progress) {
    const int total = static_cast<int>(data.size() / 128);
    if (!total || data.size() % 128) throw std::runtime_error("invalid latents");
    std::vector<float> pcm(static_cast<size_t>(total) * 3840);
    Decoder decoder(path);
    const int overlap=Decoder::overlap();
    int window=decoder.window();
    if (const char* v=std::getenv("ACEMUSIC_DECODE_WINDOW")) {
        const int requested=std::atoi(v);
        if (requested>overlap && requested%16==0) window=requested;
        else std::fprintf(stderr,"[decoder] ignoring ACEMUSIC_DECODE_WINDOW='%s': need a multiple of 16 above %d\n",v,overlap);
    }
    int last=std::max(0,total-window),pos=0,windows=0;
    using clock=std::chrono::steady_clock;
    const auto since=[](clock::time_point t) { return std::chrono::duration<double>(clock::now()-t).count(); };
    double network=0;
    const Synthesis synthesis;
    // The inverse STFT runs on the CPU while the device computes the next window. Windows
    // write separate samples. A future from std::async joins on destruction.
    std::future<double> pending;
    double synthesized=0;
    for(int start=0;pos<total;start=std::min(last,start+window-overlap)) {
        if (progress) progress("decode", pos, total);
        const int n=std::min(total,window),end=start==last?total:start+n-overlap/2;
        const auto t0=clock::now();
        auto spec=decoder.predict(data.data()+size_t(start)*128,n);
        network+=since(t0);
        if (pending.valid()) synthesized+=pending.get();
        float *left=pcm.data()+size_t(pos)*1920, *right=left+size_t(total)*1920;
        pending=std::async(std::launch::async,[&synthesis,&since,spec=std::move(spec),n,start,pos,end,left,right] {
            const auto t1=clock::now();
            synthesis(spec.data(),n*4,(pos-start)*1920,(end-start)*1920,left,right);
            return since(t1);
        });
        ++windows;
        pos=end;
    }
    synthesized+=pending.get();
    std::fprintf(stderr,"[decoder] %d frames in %d windows of %d, network %.2f s, synthesis %.2f s\n",
                 total,windows,std::min(total,window),network,synthesized);
    if(std::any_of(pcm.begin(),pcm.end(),[](float x){return !std::isfinite(x);}))
        throw std::runtime_error("nonfinite PCM");
    // Unnormalized: callers restore any source opening first, then apply one output gain.
    return pcm;
}
