#ifndef ACEMUSIC_C_API_V1_H
#define ACEMUSIC_C_API_V1_H
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  define ACEMUSIC_CALL __cdecl
#  if defined(ACEMUSIC_BUILD_DLL)
#    define ACEMUSIC_API __declspec(dllexport)
#  else
#    define ACEMUSIC_API __declspec(dllimport)
#  endif
#else
#  define ACEMUSIC_CALL
#  define ACEMUSIC_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define ACEMUSIC_ABI_VERSION_1 1u

typedef struct {
    uint32_t size;
    char message[1024];
} acemusic_error_v1;

/* Synchronous worker-thread API. Borrowed pointers must live through render.
 * Model files are loaded one stage at a time. Callbacks must not reenter render.
 * Return nonzero from the callback to cancel at the next progress boundary. */
typedef int32_t (ACEMUSIC_CALL *acemusic_progress_v1)(
    void* user, const char* stage, uint32_t current, uint32_t total);

typedef struct {
    uint32_t size;
    uint32_t steps;
    uint64_t seed;
    const char* models_dir;
    const int32_t* prompt_ids;
    const int32_t* lyric_ids;
    const int32_t* music_ids;
    uint32_t prompt_count;
    uint32_t lyric_count;
    uint32_t music_count;
    uint32_t prefix_frames;
    const float* prefix_latents; /* Prefix frames x 128. Music IDs include prefix. */
    acemusic_progress_v1 progress;
    void* user;
    /* Optional source restoration for audio continuation. Requires prefix_frames.
     * The source is pasted over the opening up to the last prefix frame, with an
     * equal-power crossfade, before the single output gain is chosen. Requests
     * sized below these fields keep the decoded opening. */
    const float* source_samples; /* Planar, source_frames per channel. */
    uint64_t source_frames;
    uint32_t source_channels; /* 1 or 2. */
    uint32_t source_rate;
    float crossfade_seconds; /* 0 to 1. init_request sets 0.03. */
    int32_t gain_match; /* Nonzero matches the source RMS to the decoded opening. Default 1. */
} acemusic_render_request_v1;

/* Smallest accepted render request: the fields before source restoration. */
#define ACEMUSIC_RENDER_REQUEST_V1_MIN_SIZE \
    ((uint32_t)(offsetof(acemusic_render_request_v1, user) + sizeof(void*)))

typedef struct {
    uint32_t size;
    uint32_t sample_rate;
    uint32_t channels;
    uint32_t reserved;
    uint64_t frames; /* Per channel. */
    const float* samples; /* Planar, library-owned. Release through free_audio. */
} acemusic_audio_v1;

/* Samples music IDs from a tokenized Flash chat/plan/score prefix.
 * The host owns output_ids with capacity max_new_tokens. Optional loop_noise
 * holds (prefix_count + max_new_tokens) x 2048 floats for Torch parity. */
typedef struct {
    uint32_t size;
    uint32_t prefix_count;
    uint32_t max_new_tokens;
    uint32_t seed;
    const char* models_dir;
    const int32_t* prefix_ids;
    const float* loop_noise;
    acemusic_progress_v1 progress;
    void* user;
} acemusic_sample_request_v1;

enum {
    ACEMUSIC_OK_V1 = 0,
    ACEMUSIC_INVALID_ARGUMENT_V1 = 1,
    ACEMUSIC_CANCELLED_V1 = 2,
    ACEMUSIC_RENDER_FAILED_V1 = 3
};

typedef struct {
    uint32_t size;
    uint32_t version;
    void (ACEMUSIC_CALL *init_request)(acemusic_render_request_v1*);
    int32_t (ACEMUSIC_CALL *render)(const acemusic_render_request_v1*, acemusic_audio_v1**, acemusic_error_v1*);
    void (ACEMUSIC_CALL *free_audio)(acemusic_audio_v1*);
    void (ACEMUSIC_CALL *init_sample)(acemusic_sample_request_v1*);
    int32_t (ACEMUSIC_CALL *sample_music)(const acemusic_sample_request_v1*, int32_t* output_ids,
                                          uint32_t* output_count, acemusic_error_v1*);
} acemusic_api_v1;

ACEMUSIC_API const acemusic_api_v1* ACEMUSIC_CALL acemusic_get_api(uint32_t version);

#ifdef __cplusplus
}
#endif
#endif
