# acemusic.cpp

Native C++17 / GGML implementation in progress for [ACE Music V1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash). The native LM plans a song, optionally writes or follows an ABC score, and samples music codes. The DiT turns those codes and the text conditions into 128-channel latents. The spectral decoder renders a 48 kHz stereo WAV. Cover mode uses a local YuE2 SheetSage2 transcription.

Based on [ACE Music](https://acemusic.ai) v1 Flash. Review the [Community License Agreement and Acceptable Use Policy](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE), including attribution requirements and the separate terms for music generation services, before deploying or redistributing the model.

## Build

```sh
git submodule update --init --recursive
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
```

For CUDA add `-DACEMUSIC_CUDA=ON` at configure time. The GGML submodule is pinned to the same shared fork revision as sa3.cpp. Use `ACEMUSIC_DEVICE=cpu` to force CPU execution. Other backend toggles are untested.

## Download the models

Use Python 3.11 in a virtual environment. Install the driver dependencies and download the [converted GGUF bundle](https://huggingface.co/thepatch/ACE-Music-V1-Flash-GGUF).

```sh
python -m pip install -r tools/requirements.txt
python tools/download_models.py
```

The equivalent launchers are `models.cmd` and `./models.sh`. The downloader checks a pinned SHA-256 manifest before installing weights and tokenizers. Use `--dry-run` to list files, `--stage decoder` for one component, or `--models-dir` for another folder. A different existing file is preserved unless you pass `--replace`. Keep the supplied LICENSE and NOTICE with the models.

## Convert directly from the original checkpoint

Review the [weight license](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE) before using or distributing checkpoints. The MIT license here applies to this project's code. Weights, reference source and build products stay outside version control.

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

From the repository root with the Python environment active, run the four-bar example on a Windows CUDA build. Use a new output directory each time.

```sh
python tools/generate.py "Warm jazz trio with piano, brushed drums and upright bass" --score examples/after-hours.abc --seconds 8 --seed 37 --bin build-cuda/bin/Release --out runs/jazz --render
```

The result is `runs/jazz/output.wav`. The included ABC score requests 112 BPM in D minor. The raw eight-second test take measured approximately 109.4 BPM from its onsets. Score metadata guides generation and does not guarantee a DAW grid match. The renderer leaves the timing untouched.

## Cover a WAV

Install [YuE2](https://github.com/betweentwomidnights/yuey.cpp) with its native transcription CLI and SheetSage2 GGUF. Review the separate terms for [SheetSage2](https://huggingface.co/m-a-p/SheetSage2) and [MERT-v2](https://huggingface.co/m-a-p/MERT-v2-FullSong). The ACE Music download does not include those assets.

```sh
python tools/generate.py "Cinematic trip hop with cello and nylon guitar" --cover song.wav --yue2-bin ../yue2.cpp/build-cuda/bin/Release --bin build-cuda/bin/Release --out runs/remix --render
```

The driver finds a sibling `yue2.cpp` checkout by default. For a separate installation, put its binaries on PATH and set `YUE2_MODELS_DIR` or supply `--transcription-model` for the GGUF. The source stays local. Both engines use the same transcriber, so this path compares arrangements from a common score. It does not transfer the source waveform, singer identity or lyrics.

- The driver saves `transcription.abc`, `transcription.mid` and `events.json`. Source duration and score headers supply the defaults. Inspect tempo and meter changes before syncing to a DAW.
- Use `--transfer-melody` for instrumental covers to move vocal notes into the instrumental part with YuE2's planner. This requires the YuE2 generation assets under `YUE2_MODELS_DIR`. The resulting `instrumental.abc` can be used by either engine. For vocals, supply `--lyrics` and `--language` instead.
- Use `--plan-only` for a first pass, edit the ABC, then pass it to `--score` with the saved `--plan`. Choose a new output folder for the second run.

## Plan and sample

Run from the repository root with the Python environment active. PyTorch can use a CPU-only wheel. The Python driver handles tokenization, YAML, stage handoff and the seed-42 initial state table. GGML runs all learned layers. The native sampler uses a separate seed. Each stage runs in a fresh process to release device memory.

```sh
python tools/generate.py "Warm jazz trio with brushed drums" --bpm 112 --key "D minor" --meter 4 --seconds 8 --seed 37 --out runs/trio
python tools/generate.py "Jazz piano trio" --score examples/after-hours.abc --seconds 8 --out runs/score
```

Use a new output directory for each run. On Windows the default binary directory is `build/bin/Release`. Pass `--bin build-cuda/bin/Release` for a separate CUDA build. The single-configuration Linux default is `build/bin`.

- Use `--lyrics lyrics.txt --language en` for vocals. The language code is needed when the plan does not identify the lyrics. Instrumentals use `zxx`.
- Use `--plan-only` to inspect and edit `plan.yaml`, then pass `--plan runs/trio/plan.yaml` on a new run. The planner can produce malformed YAML. Its raw output is in `planner.txt`.
- Use `--score` to follow an existing ABC file. Simple Q, M and K headers set quarter-note BPM, meter numerator and key. Explicit options override those fields in the plan and text conditioning. They leave the supplied notation unchanged. BPM is also given to the planner at the start. Key, meter and duration are applied before score and music sampling. Measure the result before relying on its timing or key.
- Use `--generate-score` to have the model write ABC. The default ceiling is 8192 tokens. Short requests can produce repeated bars. Set `--max-score-tokens` to limit work. Unclosed scores are saved as `partial.abc` and trimmed to the last barline in `score.abc`. Check voice lengths before reusing a trimmed score.
- Use `--max-tokens 25` for a short sampling check or `--greedy` to disable random draws. The music stage stops at EOS or the duration ceiling of 25 tokens per second, up to 600 seconds. The combined prefix and generation budget is 32768 tokens.

### Output files

`music.i32` contains raw music codes in the range 0–32767. `prompt.i32` and `lyric.i32` contain DiT tokenizer IDs, limited to 512 and 2048 respectively. The three matching `.f32` files are row-major projected conditions with 2048 values per row. All binary files are headerless little-endian. `condition.json` records the dimensions. The decoder requires the flow model's 128-wide latent output.

### Model internals

The LM visits layers 0–7, 8–15 twice, then 16–23. The core uses orthogonal injection of the first projected write on both visits. Every visit owns its own causal convolution and delta-rule state or attention KV cache. The two 24-layer causal text towers share the graph implementation and reset state between encoders. The music head evaluates only the code rows and two stop rows. Sampling uses a frequency-based repetition penalty over recent stage history, temperature scaling, top-k and top-p in that order.

## Flow and decode

Omit `--render` to stop after conditioning. Rerender a saved run without rerunning the LM or text encoders using the following commands. The final arguments to the flow binary are seed, step count and solver.

```sh
build-cuda/bin/Release/acemusic-flow.exe models/dit.gguf runs/jazz runs/jazz/latent.f32 37 15 ab3
build-cuda/bin/Release/acemusic-decode.exe models/decoder.gguf runs/jazz/latent.f32 runs/jazz/output.wav
```

The driver defaults to `--solver ab3 --steps 15`. AB3 starts with a midpoint evaluation and takes 16 network evaluations per window. Euler uses one evaluation per step. Both use shift 1 and unit guidance. The network alternates scan direction in the delta layers, applies bidirectional attention and refines the audio rows in layers 18 through 23. The flow executable uses FP32 matrix arithmetic and defaults GGML_CUDA_TF32 to zero for numerical stability.

The first window covers up to 256 frames. Later windows add up to 512 frames and reuse 256 frames of context. Each locks 240 previous frames and blends the last 16 in latent space. This is an offline render with one final decoder pass. Live PCM streaming and waveform continuation are separate work.

On single-configuration Linux builds use `build/bin/acemusic-flow` and `build/bin/acemusic-decode`. Decoder input is headerless little-endian float32, time-major with 128 values per frame at 25 Hz. Each frame produces 1920 stereo samples at 48 kHz. The decoder uses 48-frame windows with 32 frames of overlap to limit the temporary memory for the final 7×7 convolution. The centered inverse STFT runs on CPU. Output is signed 16-bit PCM. If either channel exceeds full scale, one shared gain reduces the stereo peak to 0.98 before quantization.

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

The shared fork can call `.github/workflows/ggml-check.yml` with a GGML revision. The CPU jobs run weight-free checks and the CUDA job compiles only. The manually dispatched Windows preview builds a portable, dynamically loaded GGML CUDA backend separately. Its artifact key includes the GGML pin, CUDA version, MSVC toolset and builder script hash. The packaging job verifies provenance and checks the pin and toolchain before using the DLLs. Matching artifacts can be reused for up to 90 days. No tag or GitHub release is created. The Windows preview still needs Python for the driver. Multi-platform release automation and the host library API are pending.

## Remaining inference work

1. Validate long-form audio across window boundaries and add live PCM streaming.
2. Measure rendered tempo and key across a wider corpus and test score editing with yue2.cpp. Evaluate source-conditioned continuations separately.

The backend loader adapts yue2.cpp's GGUF code and the WAV writer adapts sa3.cpp. The reference decoder is used only by tests. No audio.cpp runtime is required.
