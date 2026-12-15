#include "decoder.h"
#include "render.h"
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <fstream>

namespace acemusic {
// Centered, periodic Hann synthesis. The model omits Nyquist.
void synthesize(const float *spec,int frames,float *pcm) {
    using C=std::complex<double>;
    constexpr int N=4096, hop=480;
    const double tau=2*std::acos(-1.);
    std::vector<double> sum(frames*hop),norm(sum.size());
    std::vector<C> a(N);
    for(int t=0;t<frames;t++) {
        for(int k=0;k<N/2;k++) {
            a[k]={spec[t*2048+k],spec[(frames+t)*2048+k]};
            if(k) a[N-k]=std::conj(a[k]);
        }
        a[N/2]=0;
        for(int i=1,j=0;i<N;i++) {
            int bit=N/2;
            while(j&bit) { j^=bit; bit>>=1; }
            j^=bit;
            if(i<j) std::swap(a[i],a[j]);
        }
        for(int len=2;len<=N;len*=2) {
            C step=std::polar(1.,tau/len);
            for(int i=0;i<N;i+=len) {
                C w=1;
                for(int k=i;k<i+len/2;k++,w*=step) {
                    C v=w*a[k+len/2];
                    a[k+len/2]=a[k]-v;
                    a[k]+=v;
                }
            }
        }
        for(int i=0;i<N;i++) {
            int j=t*hop+i-N/2;
            if(j<0 || j>=frames*hop) continue;
            double win=.5-.5*std::cos(tau*i/N);
            sum[j]+=win*a[i].real()/N;
            norm[j]+=win*win;
        }
    }
    for(size_t i=0;i<sum.size();i++) pcm[i]=float(sum[i]/norm[i]);
}
}

std::vector<float> acemusic::decode_pcm(const std::string& path, const std::vector<float>& data,
                                       const StageProgress& progress) {
    const int total = static_cast<int>(data.size() / 128);
    if (!total || data.size() % 128) throw std::runtime_error("invalid latents");
    std::vector<float> pcm(static_cast<size_t>(total) * 3840);
    auto model=detail::load_gguf_raw(path.c_str());
    if(model.string("acemusic.stage")!="decoder") throw std::runtime_error("expected decoder GGUF");
    Decoder decoder(model);
    const int overlap=Decoder::overlap;
    int window=decoder.window();
    if (const char* v=std::getenv("ACEMUSIC_DECODE_WINDOW")) {
        const int requested=std::atoi(v);
        if (requested>overlap && requested%16==0) window=requested;
        else std::fprintf(stderr,"[decoder] ignoring ACEMUSIC_DECODE_WINDOW='%s': need a multiple of 16 above %d\n",v,overlap);
    }
    int last=std::max(0,total-window),pos=0,windows=0;
    using clock=std::chrono::steady_clock;
    double network=0,synthesis=0;
    for(int start=0;pos<total;start=std::min(last,start+window-overlap)) {
        if (progress) progress("decode", pos, total);
        int n=std::min(total,window),end=start==last?total:start+n-overlap/2;
        auto t0=clock::now();
        auto spec=decoder.predict(data.data()+start*128,n);
        auto t1=clock::now();
        std::vector<float> chunk(n*1920);
        for(int ch=0;ch<2;ch++) {
            synthesize(spec.data()+ch*2*2048*n*4,n*4,chunk.data());
            std::copy(chunk.begin()+(pos-start)*1920,chunk.begin()+(end-start)*1920,
                      pcm.begin()+(ch*total+pos)*1920);
        }
        network+=std::chrono::duration<double>(t1-t0).count();
        synthesis+=std::chrono::duration<double>(clock::now()-t1).count();
        ++windows;
        pos=end;
    }
    std::fprintf(stderr,"[decoder] %d frames in %d windows of %d, network %.2f s, synthesis %.2f s\n",
                 total,windows,std::min(total,window),network,synthesis);
    if(std::any_of(pcm.begin(),pcm.end(),[](float x){return !std::isfinite(x);}))
        throw std::runtime_error("nonfinite PCM");
    // Unnormalized: callers restore any source opening first, then apply one output gain.
    return pcm;
}
