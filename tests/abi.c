#include "acemusic/c_api_v1.h"
#include <string.h>

int main(void) {
    const acemusic_api_v1* api = acemusic_get_api(ACEMUSIC_ABI_VERSION_1);
    if (!api || api->version != 1 || api->size < sizeof(*api) || acemusic_get_api(0))
        return 1;

    acemusic_render_request_v1 request;
    acemusic_sample_request_v1 sampling;
    acemusic_error_v1 error = {sizeof(error), {0}};
    acemusic_audio_v1* audio = 0;
    uint32_t count = 5;
    int32_t id = 0;
    api->init_request(&request);
    api->init_sample(&sampling);
    if (request.size != sizeof(request) || request.steps != 15 ||
        request.crossfade_seconds != 0.03f || request.gain_match != 1 ||
        sampling.size != sizeof(sampling))
        return 2;
    if (api->render(&request, &audio, &error) != ACEMUSIC_INVALID_ARGUMENT_V1 ||
        audio || !error.message[0])
        return 3;
    if (api->sample_music(&sampling, &id, &count, &error) != ACEMUSIC_INVALID_ARGUMENT_V1 ||
        count || !error.message[0])
        return 4;
    /* A request sized before source restoration is still validated, and one smaller is not. */
    request.size = ACEMUSIC_RENDER_REQUEST_V1_MIN_SIZE;
    if (api->render(&request, &audio, &error) != ACEMUSIC_INVALID_ARGUMENT_V1 ||
        strstr(error.message, "invalid render request"))
        return 5;
    request.size = ACEMUSIC_RENDER_REQUEST_V1_MIN_SIZE - 1;
    if (api->render(&request, &audio, &error) != ACEMUSIC_INVALID_ARGUMENT_V1 ||
        !strstr(error.message, "invalid render request"))
        return 6;
    {
        /* Restoration needs an encoded opening to restore over. */
        static const int32_t ids[2] = {1, 2};
        static const float pcm[4] = {0, 0, 0, 0};
        api->init_request(&request);
        request.models_dir = ".";
        request.prompt_ids = ids;
        request.lyric_ids = ids;
        request.music_ids = ids;
        request.prompt_count = request.lyric_count = request.music_count = 2;
        request.source_samples = pcm;
        request.source_frames = 4;
        request.source_channels = 1;
        request.source_rate = 48000;
        if (api->render(&request, &audio, &error) != ACEMUSIC_INVALID_ARGUMENT_V1 ||
            !strstr(error.message, "invalid source restoration"))
            return 7;
    }
    api->free_audio(audio);
    return 0;
}
