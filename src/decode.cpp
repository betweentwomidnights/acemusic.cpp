#include "decoder.h"
#include "wav.h"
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

int main(int argc,char **argv) try {
    using namespace acemusic;
    if(argc!=4) throw std::runtime_error("ACE Music https://acemusic.ai\nusage: acemusic-decode decoder.gguf latent.f32 output.wav");
    std::ifstream in(argv[2],std::ios::binary|std::ios::ate);
    const int64_t bytes=in.tellg();
    if(bytes<=0 || bytes%512 || bytes/512>500000) throw std::runtime_error("invalid latent file");
    int total=int(bytes/512);
    std::vector<float> data(bytes/4),pcm(size_t(total)*3840);
    if(!in.seekg(0).read(reinterpret_cast<char*>(data.data()),bytes)) throw std::runtime_error("read failed");
    auto model=detail::load_gguf_raw(argv[1]);
    if(model.string("acemusic.stage")!="decoder") throw std::runtime_error("expected decoder GGUF");
     // Bound the 7x7 im2col workspace on an 8 GiB GPU. Keep 16 latent frames of context per edge.
    constexpr int window=48, overlap=32;
    int last=std::max(0,total-window),pos=0;
    for(int start=0;pos<total;start=std::min(last,start+window-overlap)) {
        int n=std::min(total,window),end=start==last?total:start+n-overlap/2;
        auto spec=predict(model,data.data()+start*128,n);
        std::vector<float> chunk(n*1920);
        for(int ch=0;ch<2;ch++) {
            synthesize(spec.data()+ch*2*2048*n*4,n*4,chunk.data());
            std::copy(chunk.begin()+(pos-start)*1920,chunk.begin()+(end-start)*1920,
                      pcm.begin()+(ch*total+pos)*1920);
        }
        pos=end;
    }
    if(std::any_of(pcm.begin(),pcm.end(),[](float x){return !std::isfinite(x);}))
        throw std::runtime_error("nonfinite PCM");
    // Apply a single gain to the whole stereo take before PCM16 conversion.
    float peak=0;
    for (float x:pcm) peak=std::max(peak,std::abs(x));
    if (peak>1.f) {
        float gain=0.98f/peak;
        fprintf(stderr,"[decoder] peak %.4f, stereo gain %.4f\n",peak,gain);
        for (float &x:pcm) x*=gain;
    }
    write_wav_planar(argv[3],pcm.data(),total*1920,2,48000);
    return 0;
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
