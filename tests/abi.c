#include "acemusic/c_api_v1.h"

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
        sampling.size != sizeof(sampling))
        return 2;
    if (api->render(&request, &audio, &error) != ACEMUSIC_INVALID_ARGUMENT_V1 ||
        audio || !error.message[0])
        return 3;
    if (api->sample_music(&sampling, &id, &count, &error) != ACEMUSIC_INVALID_ARGUMENT_V1 ||
        count || !error.message[0])
        return 4;
    api->free_audio(audio);
    return 0;
}
