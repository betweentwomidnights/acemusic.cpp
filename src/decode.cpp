#include "render.h"
#include "job_progress.h"
#include "restore.h"
#include "wav.h"
#include <cstring>
#include <fstream>
#include <string>

namespace {
const char* usage =
    "ACE Music https://acemusic.ai\n"
    "usage: acemusic-decode decoder.gguf latent.f32 output.wav\n"
    "       [--restore source.wav prefix-end-ms] [--crossfade-ms 30] [--no-gain-match]\n"
    "       [--reconstructed reconstructed.wav]\n"
    "--restore pastes the source over the opening before the output gain is chosen.";

double parse_ms(const char* value) {
    std::size_t end;
    const double ms = std::stod(value, &end);
    if (value[end] || !std::isfinite(ms) || ms < 0) throw std::runtime_error("invalid time in milliseconds");
    return ms;
}
}

int main(int argc,char **argv) try {
    using namespace acemusic;
    if(argc<4) throw std::runtime_error(usage);
    const char *source=nullptr,*reconstructed=nullptr;
    double end_ms=0;
    RestoreParams params;
    for(int i=4;i<argc;++i) {
        const std::string flag=argv[i];
        if(flag=="--restore" && i+2<argc) { source=argv[++i]; end_ms=parse_ms(argv[++i]); }
        else if(flag=="--crossfade-ms" && i+1<argc) params.crossfade_seconds=parse_ms(argv[++i])/1000;
        else if(flag=="--no-gain-match") params.gain_match=false;
        else if(flag=="--reconstructed" && i+1<argc) reconstructed=argv[++i];
        else throw std::runtime_error(usage);
    }
    if(!source && reconstructed) throw std::runtime_error("--reconstructed requires --restore");

    std::ifstream in(argv[2],std::ios::binary|std::ios::ate);
    const int64_t bytes=in.tellg();
    if(bytes<=0 || bytes%512 || bytes/512>500000) throw std::runtime_error("invalid latent file");
    const int total=int(bytes/512), frames=total*1920;
    std::vector<float> data(bytes/4);
    if(!in.seekg(0).read(reinterpret_cast<char*>(data.data()),bytes)) throw std::runtime_error("read failed");
    const auto report = job_progress_writer(std::filesystem::u8path(argv[3]).parent_path());
    auto pcm = decode_pcm(argv[1], data, report);
    if (report) report("decode", total, total);

    if(source) {
        if(reconstructed) {
            // The decoder's own opening, with its own output gain, for auditioning against the splice.
            auto audition=pcm;
            normalize_peak(audition,"reconstructed");
            write_wav_planar(reconstructed,audition.data(),frames,2,48000);
        }
        int source_frames,source_channels,source_rate;
        const auto audio=read_wav_planar(source,source_frames,source_channels,source_rate);
        restore_source(pcm,frames,2,48000,audio.data(),source_frames,source_channels,source_rate,
                       std::llround(end_ms*48),params);
    }
    normalize_peak(pcm,"decoder");
    write_wav_planar(argv[3],pcm.data(),frames,2,48000);
    return 0;
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
