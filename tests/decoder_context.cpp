// Checks decoder_context() against the decoder's time axis computed the long way: transposed
// convolutions with inserted zeros, and one pass per latent frame to see which samples move.
#include "decoder.h"
#include <cstdio>

using Reach = std::vector<char>;   // which positions depend on the changed latent frame

static Reach correlate(const Reach &x, int kernel) {
    Reach y(x.size());
    for (int i = 0; i < int(x.size()); i++)
        for (int k = 0; k < kernel; k++) {
            const int at = i + k - kernel / 2;
            if (at >= 0 && at < int(x.size()) && x[at]) y[i] = 1;
        }
    return y;
}

static Reach upsample(const Reach &x, int stride) {
    if (stride == 1) return correlate(x, 3);
    const int kernel = 2 * stride;
    Reach y(x.size() * stride);
    for (int i = 0; i < int(x.size()); i++)
        for (int k = 0; k < kernel; k++) {
            const int at = i * stride + k - 1;
            if (x[i] && at >= 0 && at < int(y.size())) y[at] = 1;
        }
    return y;
}

int main() {
    constexpr int frames = 48, middle = 24, samples = 1920;
    Reach x(frames);
    x[middle] = 1;
    x = upsample(correlate(x, 3), 1);   // pre-split block
    for (int i = 0; i < acemusic::decoder_blocks; i++)
        x = upsample(correlate(x, 3), acemusic::stream_time_stride(i));
    x = correlate(x, 7);
    int first = frames * samples, last = -1;
    for (int t = 0; t < int(x.size()); t++)
        if (x[t]) {
            first = std::min(first, t * 480 - 2047);
            last = std::max(last, t * 480 + 2047);
        }
    const int before = middle - first / samples, after = last / samples - middle;
    const int expected = std::max(before, after), actual = acemusic::decoder_context();
    std::printf("a latent frame moves samples of %d frames before and %d after it, context %d\n", before, after, actual);
    return x.size() == frames * 4 && expected == actual ? 0 : 1;
}
