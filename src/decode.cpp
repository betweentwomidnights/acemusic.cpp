#include "render.h"
#include "wav.h"
#include <fstream>

int main(int argc,char **argv) try {
    using namespace acemusic;
    if(argc!=4) throw std::runtime_error("ACE Music https://acemusic.ai\nusage: acemusic-decode decoder.gguf latent.f32 output.wav");
    std::ifstream in(argv[2],std::ios::binary|std::ios::ate);
    const int64_t bytes=in.tellg();
    if(bytes<=0 || bytes%512 || bytes/512>500000) throw std::runtime_error("invalid latent file");
    int total=int(bytes/512);
    std::vector<float> data(bytes/4);
    if(!in.seekg(0).read(reinterpret_cast<char*>(data.data()),bytes)) throw std::runtime_error("read failed");
    auto pcm = decode_pcm(argv[1], data);
    write_wav_planar(argv[3],pcm.data(),total*1920,2,48000);
    return 0;
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
