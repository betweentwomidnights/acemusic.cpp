# acemusic.cpp

Native C++17 / GGML runtime, command-line driver and HTTP server for [ACE Music V1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash). The native LM plans a song, optionally writes or follows an ABC score, and samples music codes. The DiT turns those codes and the text conditions into 128-channel latents. The spectral decoder renders a 48 kHz stereo WAV. Cover mode uses a local YuE2 SheetSage2 transcription.

Based on [ACE Music](https://acemusic.ai) v1 Flash. Review the [Community License Agreement and Acceptable Use Policy](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE), including attribution requirements and the separate terms for music generation services, before deploying or redistributing the model.

## Build

```sh
git submodule update --init --recursive
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
```

For CUDA add `-DACEMUSIC_CUDA=ON` at configure time. The GGML submodule is pinned to the same shared fork revision as sa3.cpp. Use `ACEMUSIC_DEVICE=cpu` to force CPU execution. For Vulkan, configure with `-DACEMUSIC_VULKAN=ON` and select `ACEMUSIC_DEVICE=Vulkan0`. Vulkan builds require the Vulkan headers and loader, glslc, and SPIR-V Headers.

## Download the models

Download the [converted GGUF bundle](https://huggingface.co/thepatch/ACE-Music-V1-Flash-GGUF) with curl. No Python is needed.

```sh
./models.sh
```

On Windows without Git Bash, run `models.cmd`. Both scripts pin a model revision and the SHA-256 of its checksum manifest, and verify every file before installing it. An interrupted download resumes. Use `--dry-run` to list files, `--stage decoder` for one component, or `--out` for another folder. A different existing file is preserved unless you pass `--replace`. Keep the supplied LICENSE and NOTICE with the models.

## Convert directly from the original checkpoint

The optional source-tree conversion and reference tests use Python. These tools are excluded from the native release packages. Review the [weight license](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE) before using or distributing checkpoints. The MIT license here applies to this project's code. Weights, reference source and build products stay outside version control.

```sh
python -m pip install -r tools/requirements.txt
hf download ACE-Music/ACE-Music-V1-Flash --revision 24af681c6be59f85cca8213a898de2e0b854ea04 --local-dir models --include "decoder/*" "dit/*" "lm-int8/*" "LICENSE" "config.json"
python tools/convert.py models
```

Pass stage names after the directory to convert a subset. Each GGUF stores the stage configuration and tensors. Tokenizer files remain external. The LM includes its loop parameters. Grouped packed W8 values become Q8_0 with FP16 scales. The decoder uses OIHW filters with spatial reversal for transpose convolutions. The DiT includes the prompt and lyrics towers.

| File | Tensors | Size in GiB | Tested operation |
|---|---:|---:|---|
| lm-int8.gguf | 323 | 2.44 | Looped planning and music sampling |
| dit.gguf | 1003 | 5.47 | Text towers, music conditioning and flow sampling |
| decoder.gguf | 76 | 0.34 | Latent through stereo PCM |

The driver runs each stage in its own process. The flow loader skips the text towers after conditioning. The complete path has run on an 8 GiB RTX 5070 Laptop GPU.

## Generate a WAV

The packaged driver looks for the inference stages next to itself. For a source build, run `build/bin/acemusic-generate`, or `build/bin/Release/acemusic-generate.exe` on Windows.

```sh
bin/acemusic-generate "Warm jazz trio with piano, brushed drums and upright bass" \
  --score examples/after-hours.abc --seconds 8 --seed 37 --out runs/jazz
```

The included score requests 112 BPM in D minor. Score metadata guides generation. It does not enforce a DAW grid. Choose a new output directory per run.

## Plan and sample

- Use `--plan-only` to write `plan.yaml`, then pass it back with `--plan` to skip planning. The raw model plan is saved to `planner.txt`.
- Use `--score` to follow a completed ABC score, `--score-prefix` to continue an ABC opening, or `--generate-score` to have Flash write a score. Add `--edit-score --bpm 112 --key "D minor"` to retime or transpose a compatible two-voice score.
- Use `--lyrics lyrics.txt --language en` for vocals. The language code is needed when the plan does not identify the lyrics.
- Use `--max-tokens 25` for a short sample or `--greedy` to disable random draws. The LM can stop before the requested duration.
- The native driver draws the fixed initial LM noise with its own generator. Exact seeded output can differ from the development Torch driver.

## Cover or arrange from a WAV

Install [YuE2](https://github.com/betweentwomidnights/yuey.cpp) with its native transcription CLI and SheetSage2 GGUF. Review the separate terms for [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) and [MERT-v2](https://huggingface.co/m-a-p/MERT-v2-FullSong). The Flash model bundle does not include these assets.

```sh
bin/acemusic-generate "Develop this motif into cinematic trip-hop" --arrange-from opening.wav \
  --transcriber /path/to/yue2-transcribe --transcription-model /path/to/sheetsage2.gguf \
  --seconds 40 --out runs/arrangement
```

Use `--cover` for a new performance of the transcribed score. With `--arrange-from`, Flash preserves the transcribed opening as an ABC prefix and writes more bars. The generated WAV is a fresh performance from the beginning. The output includes the ABC and MIDI transcription, the events JSON, and the score used for the render.

## Continue from source audio

The official Flash weights do not include waveform encoders. This path uses native ports of the optional HoppouAI [music tokenizer](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-Audio-Tokenizer) and [latent translator](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-Latent-Encoder), plus the native YuE2 VAE encoder. The [GGUF bundle](https://huggingface.co/thepatch/ACE-Music-V1-Flash-GGUF#audio-continuation) has both encoders ready to use, but `models.sh` leaves them out. Review their terms, and get the YuE2 VAE GGUF separately under its own.

```sh
curl -LO https://huggingface.co/thepatch/ACE-Music-V1-Flash-GGUF/resolve/main/flash-tokenizer.gguf
curl -LO https://huggingface.co/thepatch/ACE-Music-V1-Flash-GGUF/resolve/main/flash-translator.gguf

bin/acemusic-generate "Continue this groove with a stronger breakbeat" \
  --audio-from opening.wav --semantic-model flash-tokenizer.gguf \
  --vae-encoder /path/to/yue2-vae-encode --vae /path/to/yue2-vae.gguf \
  --translator flash-translator.gguf --seconds 32 --out runs/continuation
```

To convert the original checkpoints yourself, run `bin/acemusic-convert-translator --semantic-tokenizer flash-audiotok-v1.safetensors flash-tokenizer.gguf` and `bin/acemusic-convert-translator flash-latent-translator-v1.safetensors flash-translator.gguf`.

Supply a mono or stereo WAV of up to 240 seconds and specify the requested **total** duration. The sampler continues from the full set of encoded source tokens. Following sa3.cpp, the DiT starts regenerating 200 ms before the end of the encoded clip, with a shorter overlap for very short clips. The decoder restores the source up to that handoff with a 30 ms equal-power crossfade. Restoration happens before the decoder chooses its single output gain, so the opening and the continuation share that gain and the seam has no level step from it. The restored source is first scaled to the RMS of the decoded opening, which matches the level the model continued from. This follows sa3.cpp's continuation splice. Pass `--no-gain-match` to restore the source at its own level, or `--crossfade-ms` to change the crossfade. The decoded mix before restoration is saved as `reconstructed.wav` with its own output gain. Use `--keep-reconstructed-opening` to audition the decoded opening.

The tokenizer reads the whole clip in one pass, so a long source takes more time and memory: about 2 GB for 48 seconds and 4 GB for 240. It runs on the same CUDA or Vulkan device as the rest of the render, in full precision, and falls back to the CPU if that fails. On Metal it uses the CPU. Set `ACEMUSIC_TOKENIZER_DEVICE` to `cpu` or a device name to choose. The VAE encodes in overlapping windows and stays near 1 GB at any length.

The YuE2 VAE uses CPU and four threads by default. Pass `--vae-device cuda` to the driver or server to use a CUDA-capable YuE2 build, `--vae-device vulkan` to use a Vulkan-capable YuE2 build, or pass `--vae-threads 12` to tune CPU encoding on a machine with enough cores. The latent translator uses the CPU. The VAE subprocess disables CUDA TF32 for closer agreement with CPU. The CUDA VAE can still produce slightly different latents, so use the CPU default for reference comparisons.

For pre-encoded audio, supply raw little-endian `int32` tokens and `float32` latents using `--audio-prefix-tokens` and `--audio-prefix-latents`. Use `--restore-source` to restore a corresponding source WAV. Each token represents one 128-wide row and 40 ms of audio. To restore the opening of an existing continuation, run `acemusic-splice --restore source.wav render.wav output.wav 30 PREFIX_END_MS`, adding `--no-gain-match` to keep the source level. A new render gets a cleaner seam from `acemusic-decode decoder.gguf latent.f32 output.wav --restore source.wav PREFIX_END_MS`, which restores the source before the output gain.

### Output files

`music.i32` contains raw music codes in the range 0–32767. `prompt.i32` and `lyric.i32` contain DiT tokenizer IDs, limited to 512 and 2048 respectively. The three matching `.f32` files are row-major projected conditions with 2048 values per row. All binary files are headerless little-endian. `condition.json` records the frame counts and seed. The decoder requires the flow model's 128-wide latent output.

### Model internals

The LM visits layers 0–7, 8–15 twice, then 16–23. The core uses orthogonal injection of the first projected write on both visits. Every visit owns its own causal convolution and delta-rule state or attention KV cache. The two 24-layer causal text towers share the graph implementation and reset state between encoders. The music head evaluates only the code rows and two stop rows. Sampling uses a frequency-based repetition penalty over recent stage history, temperature scaling, top-k and top-p in that order.

The native generation driver reuses LM weights across sampling passes within a
request, clears the causal state between passes, and releases the model before
raw WAV encoding and DiT rendering.

The Windows release CUDA backend is built with graph support. To enable
single-token LM replay for the driver or HTTP server, set
`ACEMUSIC_LM_CUDA_REPLAY=1`. For an integrated CUDA build, configure with
`-DACEMUSIC_CUDA=ON -DGGML_CUDA_GRAPHS=ON`. Fixed-shape operations can replay.
Attention still reads the exact F32 prefix, and changing ranges submit directly.
The driver runs the raw encoders, conditioning, DiT and waveform workers with
direct dispatch. Backends without the CUDA partition interface use regular
decode. Set `GGML_CUDA_DISABLE_GRAPHS=1` to force direct dispatch with the same
library, or `GGML_CUDA_PARTITION_STATS=1` to log per-plan capture and replay counts.

On Vulkan the decode graph is built once per 128 tokens and reused, with the same
tokens as a graph built for each one. `ACEMUSIC_LM_GRAPH_REUSE=0` turns this off,
and `1` turns it on for Metal, where it made no difference to the speed on an M4.

## Flow and decode

Rerender a saved run without rerunning the LM or text encoders using the following commands. The final arguments to the flow binary are seed, step count and solver.

```sh
build-cuda/bin/Release/acemusic-flow.exe models/dit.gguf runs/jazz runs/jazz/latent.f32 37 15 ab3
build-cuda/bin/Release/acemusic-decode.exe models/decoder.gguf runs/jazz/latent.f32 runs/jazz/output.wav
```

The driver defaults to `--solver ab3 --steps 15`. AB3 starts with a midpoint evaluation and takes 16 network evaluations per window. Euler uses one evaluation per step. Both use shift 1 and unit guidance. The network alternates scan direction in the delta layers, applies bidirectional attention and refines the audio rows in layers 18 through 23. The flow executable multiplies in mixed precision on GPUs and in FP32 on the CPU.

Offline renders without an encoded audio opening start with up to 768 music
frames (30.72 seconds) in the first DiT window. Later windows add up to 512
frames and reuse up to 256 frames of context, locking 240 and blending the
last 16 when all 256 are available. Raw audio continuations start from the
encoded source and use the continuation window schedule. The finished latent
stream goes through one decoder pass.

Set `ACEMUSIC_DIT_OPENING_FRAMES=256` on the CLI or native server to use a
256-frame opening for renders without an encoded audio opening. `768`
explicitly selects the default.

On GPUs the DiT multiplies FP16 operands (TF32 on CUDA) and sums in FP32. On an
RTX 5070 Laptop GPU the DiT runs about three times as fast on Vulkan and 1.7 times
as fast on CUDA, and on an M4 1.6 to 1.9 times as fast. The latents change by 60
dB or more below the signal. `ACEMUSIC_DIT_PRECISION=f32` restores FP32
multiplication and turns TF32 off on CUDA. `mixed` is the GPU default.

On single-configuration Linux builds use `build/bin/acemusic-flow` and `build/bin/acemusic-decode`. Decoder input is headerless little-endian float32, time-major with 128 values per frame at 25 Hz. Each frame produces 1920 stereo samples at 48 kHz. The decoder runs in windows with 18 frames of overlap, exactly its receptive field. A window is 48 to 128 frames long, the longest whose workspace fits in a quarter of the device's free memory. `ACEMUSIC_DECODE_WINDOW` sets a length, a multiple of 16. On the CPU a windowed decode is bit-identical to a single pass. GPU backends convolve in FP16 and round differently at other window lengths, around 50 dB below the signal. Convolutions run through GGML's direct operator, without an im2col matrix. Each transposed convolution runs as one convolution with an output channel per phase, without inserted zeros. The final 7×7 kernel runs in groups of two rows. The centered inverse STFT runs on a CPU thread while the device computes the next window. Output is signed 16-bit PCM. If either channel exceeds full scale, one shared gain reduces the stereo peak to 0.98 before quantization.

## Reference checks

```sh
git clone https://github.com/ACE-Music/ACE-Music-V1-Flash refs/upstream
git -C refs/upstream checkout f2a5da7254dd8721c67af88935448150e75cb853
cmake -S . -B build -DACEMUSIC_MODEL_TESTS=ON
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
python tests/decoder_parity.py build/bin/Release/acemusic-decode.exe --frames 51
```

The last command checks a window boundary against a single PyTorch decode. The default build has standalone sampler and Python formatting tests. With model tests enabled, the transformer test compares FP32 PyTorch on the original weights with both one-token and batched GGML execution, both text towers and the music projection. The flow test compares the Euler and AB3 outputs with an independent FP32 PyTorch graph using upstream noise and solver code. These numerical checks use short fixtures and do not measure musical quality.

## CI and packaging

The shared fork can call `.github/workflows/ggml-check.yml` with a GGML revision. Release dispatch builds Windows x64 with CUDA and Vulkan, Linux x64 and ARM64 with CPU and Vulkan, and Apple Silicon with Metal for macOS 13.3 or newer. A `v*` tag publishes packages and SHA-256 checksums. Dispatching on a branch builds preview artifacts. The Windows job reuses the attested CUDA backend across releases when the GGML revision, CUDA toolkit, MSVC toolset and builder script match. The release archives contain native binaries, the SDK, and the example score. Python is optional for source-tree reference tests and the original checkpoint conversion scripts.

For gary4local on Windows, each release has `acemusic-vVERSION-windows-x64-core.zip`, `-cuda.zip`, `-vulkan.zip`, and `SHA256SUMS-windows-x64`. Extract the core and one backend into the same directory. The CUDA package needs the CUDA 12.8 runtime DLLs on `PATH`, which gary4local installs once for all its services. `acemusic-windows-x64.zip` is the standalone CUDA package with that runtime included.

For gary4local on Linux, each architecture has `acemusic-vVERSION-PLATFORM-core.zip`, `acemusic-vVERSION-PLATFORM-vulkan.zip`, and `SHA256SUMS-PLATFORM`. Extract the two archives into the same directory and start `bin/acemusic-server`. The Vulkan plugin uses the system Vulkan loader and driver. The standalone CPU and Linux x64 Vulkan tarballs are also available.

## Embed the runtime

Install the CMake build, link `acemusic::acemusic` from `find_package(acemusic CONFIG REQUIRED)`, and include `acemusic/c_api_v1.h`. Resolve `acemusic_get_api(ACEMUSIC_ABI_VERSION_1)`, initialize requests through the function table, and release returned audio with `free_audio`. The library samples music from a tokenized Flash prefix and renders prepared DiT text IDs plus music IDs to planar float stereo at 48 kHz. It supports a fixed latent opening for audio continuation. Set `source_samples` with its frame count, channel count and rate to restore the source over that opening before the output gain. `init_request` enables RMS gain matching and a 30 ms crossfade. Requests sized to `ACEMUSIC_RENDER_REQUEST_V1_MIN_SIZE`, which ends before the source fields, are still accepted and keep the decoded opening. The host supplies the tokenizer and prompt planning, or obtains prepared IDs from the native driver. The library performs inference in process with no Python dependency.

Call the ABI on a background worker, with input memory held until it returns. The optional callback reports progress and can cancel between inference steps. A plugin should copy or enqueue the finished PCM before accessing it on the audio thread. Ship the GGML runtime libraries alongside the installed library and make them discoverable by the host loader. For a dynamically loaded Windows backend, set `GGML_BACKEND_PATH` to the accelerator DLL before first use if the plugin's DLL is outside the application directory.

## Local HTTP server

Run `bin/acemusic-server --models models`. For a source build, pass the CMake binaries with `--bin`. The server listens on loopback port 8087 and runs one generation at a time. Use `GET /health` and `GET /props` for discovery. Run `acemusic-server --props` for the same device inventory as JSON without starting a listener or loading model weights. The job API follows YuE2's session and polling conventions.

| Request | JSON fields |
|---|---|
| `POST /generate` | `prompt`, duration controls below, optional `lyrics`, `seed`, `key`, `bpm`, `abc` or `abc_prefix` |
| `POST /transcribe` | Base64 WAV `audio_data`. Returns ABC, events and MIDI through polling. |
| `POST /score/transform` | `abc` and `op`, plus `semitones` for `transpose`. Answers at once, without a job. |
| `POST /plan` | `prompt`, optional duration controls and `abc_prefix` |
| `POST /cover` | `prompt`, base64 WAV `audio_data`, optional duration controls |
| `POST /continue` | `prompt`, total duration controls, base64 WAV `audio_data`. Defaults to score continuation. |
| `GET /poll_status/<id>?consume=1` | Poll using the returned `session_id`. `progress` is the overall integer percentage, and `stage`, `step`, and `total_steps` describe the current phase. A zero total means that phase has no counter. Completed renders contain base64 `audio_data`, `audio_format`, `abc`, `rendered_abc`, `midi_files`, and `meta`. |
| `POST /cancel/<id>` | Mark the job cancelled and terminate the worker process tree if running. |

Send `target_duration` and `max_duration` together as seconds to give the model a target and a separate hard ceiling. Model output can finish earlier or later than the target. Both values must be between 0.08 and 600 seconds, and the target must be at or below the ceiling. For either Continue method, both values are total output seconds including the source. The target must extend past the source. For instance, a 22.5-second source with a target of 34 seconds and a ceiling of 48 seconds asks for about 11.5 seconds of new material and allows up to 25.5.

`/props` advertises `natural_max_seconds` for clients that let the model choose the length. The default is 120 seconds. Set `ACEMUSIC_NATURAL_MAX_SECONDS` to a whole number from 120 to 600 at launch to offer a longer natural render. Clients still send both duration fields, so explicit lengths can use the full API range. `/props` also advertises `audio_source_max_seconds`, the longest source an audio continuation takes. Servers before v0.1.10 leave it out and take 40 seconds.

The pair is required for `/generate` and `/continue`. For `/cover` or `/plan` it is optional, so covers can use the source length and plans can choose their own length. Render endpoints reject the former `duration` request field. The CLI uses `--seconds` for the target and optionally `--max-seconds` for the separate ceiling.

For a completed WAV, `meta.duration` is the actual audio length in seconds. `meta.target_duration` and `meta.max_duration` report the controls used, and `meta.finish_reason` is one of the following.

- `eos` means the sampler selected an end-of-song token.
- `duration_limit` means the sampler reached the ceiling, rounded down to a 25 Hz frame boundary.
- `token_limit` means a lower worker token budget ended the render first. This can occur with an explicit CLI `--max-tokens` limit.

Polls for active, cancelled, failed, or non-audio jobs use the existing status fields. `/props` advertises the new contract with `separate_duration_limits: true`.

Send `generate_score: true` for Flash to write a score. With `bpm` or `key` set, the driver supplies an ABC header before sampling and checks the resulting score before rendering audio. Keys use a tonic and major or minor, such as `D minor`. Send `meter` and `meter_denominator` for a signature such as 6/8. `/props` reports this feature as `validated_score_planning`. These controls guide the audio synthesis. Rendered note timing may still drift from the score.

A completed render that has a two-voice score also returns it as MIDI. `midi_files` holds base64 `transcription.mid`, `melody.mid`, `melody_vocal.mid`, `melody_instrumental.mid` and, when the score has chord symbols, `chords.mid`. `midi_data` is the same file as `transcription.mid`. Flash often plans past the duration limit, so `rendered_abc` and the MIDI stop at the last bar the audio covers while `abc` keeps the whole plan. `/transcribe` returns the same MIDI lanes. A score outside the two-voice dialect still renders, and its response leaves these fields out. So does a render with no score, such as an audio continuation.

`POST /score/transform` applies one quick edit to a score and returns the new `abc` with `changed`, `bars` and `bpm`. `op` is one of `half_time`, `double_time`, `transpose`, `melody_to_instrument`, `swap_lanes`, `drop_chords`, `rephrase_6_8`, `rephrase_4_4`, `rephrase_7_8` and `backing_6_8`. `transpose` takes whole `semitones` from -24 to 24. `/health` and `/props` list the available edits as `score_transforms`. No model is loaded, so it answers while a render runs.

`rephrase_6_8` regroups a two-voice 4/4 score around two dotted-quarter beats per bar. It preserves pitches, chord symbols and ties, and adjusts tempo to preserve the overall duration. `rephrase_4_4` is the reverse, for a 6/8 score. It also takes 3/4 and 7/8, where it keeps the tempo and holds the end of each bar longer. The tempo comes from the full bars, so a pickup doesn't change it; the pickup fills out to a bar with rests. A score already in the requested meter comes back unchanged. Audition the rephrased score to check how ACE Music interprets the new accents.

`rephrase_7_8` turns 4/4 bars into 7/8 by squeezing the last beat of each into an eighth. ACE Music plays a score marked `M:7/8` in 4/4, so each bar is written as a 4/4 bar and a 3/4 bar at twice the tempo, with an eighth as a quarter. The returned `bpm` and `bars` are therefore double the song's. The written tempo is rounded to a whole number, because ACE Music drops back into 4/4 at a fractional one. Ins becomes a 2+2+3 backing part: the chord's root or slash bass where each group starts, and the octave above on the other eighths. Where Vocal rests, the Ins melody moves there; where both play, the Ins line goes. Without chord symbols the backing stays on the key's tonic. It also takes real 7/8 bars, 6/8 by way of 4/4, and 3/4, where the last beat is held for three eighths. In our tests most takes between 91 and 120 bpm came out in 7/8, and 128 bpm was unreliable.

SheetSage2 never writes 7/8. It transcribes a song in seven with its notes in place but barred in 3/4 or 4/4. The rephrasing edits recognize such a score because its notes and chords repeat every four and eight bars of seven, and they move the barlines first. In 7/8 the notes then keep their timing. Only a bar where the transcriber counted a beat too many or too few is squeezed or stretched. `rephrase_4_4` leaves a score alone when it is already written in 4/4.

`backing_6_8` gives a 6/8 score the same kind of part, with the root on both beats. It helps ACE Music hold the triple feel at slow tempos, though takes can run off the written tempo; a whole song written at 68 bpm played at about 65.

Configure score transcription with `--transcriber` and `--transcription-model`. For raw audio continuation, configure `--semantic-model`, `--vae-encoder`, `--vae` and `--translator` at startup. Send `continuation_method` set to `audio` with base64 WAV `audio_data`. The server uses the same 200 ms early handoff and restores the opening by default. Response metadata reports the full token prefix as `audio_prefix_frames` and the fixed waveform prefix as `flow_prefix_frames` (40 ms per frame). Send `gain_match` set to `false` to keep the source level, `crossfade_ms` to change the 30 ms crossfade, or `keep_reconstructed_opening` set to `true` to audition the encoded reconstruction.

The same route accepts base64 `audio_prefix_tokens` and `audio_prefix_latents` as raw little-endian arrays or NumPy files. For that request, the decoder reconstructs the supplied prefix. The server listens only on loopback and has no authentication.

### C++ release entry points

CMake builds and installs every executable: `acemusic-generate`, `acemusic-server`, `acemusic-convert-translator` and the inference stages. Keep them in the same directory and use `--bin` if the other native stages live elsewhere. Raw continuations use `POST /continue` with `continuation_method: "audio"`, `target_duration`, `max_duration`, and base64 WAV data. The CLI and server share the same driver. The C++ driver uses a different noise generator from the earlier Rust driver, so the same seed may select a different take.

## Remaining inference work

1. Validate long-form audio across window boundaries and add live PCM streaming.
2. Measure rendered tempo and key across a wider corpus and test score editing with yue2.cpp. Evaluate source-conditioned continuations separately.
3. **TODO: LoRA training.** Revisit when a better-aligned audio tokenizer is available or a controlled comparison shows a quality gain. In our listening test, [HoppouAI v2](https://huggingface.co/HoppouAI/ACE-Music-v1-Flash-LM-HoppouAI-LoRA) changed the output but sounded worse than stock. Its tokenizer reports 22.8% exact token agreement on held-out Flash-generated songs.

The backend loader adapts yue2.cpp's GGUF code and the WAV writer adapts sa3.cpp. The reference decoder is used only by tests. No audio.cpp runtime is required.
