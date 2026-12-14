"""Plan, sample Flash music codes and encode DiT text conditions using native GGML binaries."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from tokenizers import Tokenizer
import torch
import yaml

from cover import transcribe
from conditions import chat_prompt, complete_bars, dit_text, key_pitch, score_fields


def options():
    p = argparse.ArgumentParser(description=__doc__, epilog="ACE Music https://acemusic.ai")
    p.add_argument("caption")
    p.add_argument("--lyrics", type=Path)
    p.add_argument("--language")
    p.add_argument("--bpm", type=int)
    p.add_argument("--key")
    p.add_argument("--edit-score", action="store_true",
                   help="apply BPM and same-mode key changes to a two-voice YuE2 ABC score")
    p.add_argument("--continue-from", type=Path, help="append a score-conditioned extension to this WAV")
    p.add_argument("--audio-from", type=Path, help="encode the opening using configured community encoders")
    p.add_argument("--encoder-dir", type=Path)
    p.add_argument("--encoder-python", type=Path)
    p.add_argument("--audio-prefix-tokens", type=Path, help="experimental Flash music IDs in a NumPy file")
    p.add_argument("--audio-prefix-latents", type=Path, help="matching Flash latent rows in a NumPy file")
    p.add_argument("--join-ms", type=float, help="source cut in milliseconds, default end of file")
    p.add_argument("--crossfade-ms", type=float, default=120)
    p.add_argument("--meter", type=int, help="beats per bar")
    p.add_argument("--seconds", type=float)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--plan", type=Path, help="reuse a plan YAML file")
    abc = p.add_mutually_exclusive_group()
    abc.add_argument("--score", type=Path, help="ABC file without wrapper tags")
    abc.add_argument("--score-prefix", type=Path, help="complete an ABC opening before rendering")
    abc.add_argument("--arrange-from", type=Path, help="transcribe a short WAV and extend its score")
    abc.add_argument("--cover", type=Path, help="transcribe a local WAV to an editable score using YuE2")
    p.add_argument("--yue2-bin", type=Path, help="folder containing yue2-transcribe and yue2-generate")
    p.add_argument("--transcription-model", type=Path, help="SheetSage2 MERT2 GGUF")
    p.add_argument("--transfer-melody", action="store_true", help="move vocal notes to the instrumental lane with YuE2")
    abc.add_argument("--generate-score", action="store_true")
    p.add_argument("--max-score-tokens", type=int, default=8192)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--transcribe-only", action="store_true")
    mode.add_argument("--render", action="store_true", help="run flow and decode to output.wav")
    p.add_argument("--solver", choices=["ab3", "euler"], default="ab3")
    p.add_argument("--steps", type=int, default=15, help="solver intervals per window")
    p.add_argument("--max-tokens", type=int, default=15000, help="music sampling ceiling")
    installed_bin = Path(__file__).resolve().parents[1] / "bin"
    executable = "acemusic-lm.exe" if sys.platform == "win32" else "acemusic-lm"
    default_bin = Path("build/bin/Release" if sys.platform == "win32" else "build/bin")
    if (installed_bin / executable).is_file():
        default_bin = installed_bin
    p.add_argument("--bin", type=Path, default=default_bin)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if a.transcribe_only and not a.cover:
        p.error("--transcribe-only requires --cover")
    if (a.arrange_from or a.score_prefix) and a.seconds is None:
        p.error("score continuation requires --seconds for the total arrangement")
    if a.edit_score and (not (a.score or a.cover or a.arrange_from or a.score_prefix) or (a.bpm is None and a.key is None)):
        p.error("--edit-score requires an input score and at least one of --bpm or --key")
    if bool(a.audio_prefix_tokens) != bool(a.audio_prefix_latents):
        p.error("provide both audio prefix files")
    if a.audio_from and (not a.encoder_dir or not a.encoder_python or a.audio_prefix_tokens):
        p.error("--audio-from requires --encoder-dir and --encoder-python and replaces the prefix files")
    if (a.audio_from or a.audio_prefix_tokens) and (not a.seconds or a.plan_only or a.continue_from):
        p.error("encoded audio continuation requires total --seconds, without --plan-only or --continue-from")
    if a.continue_from and not (a.score and a.render and a.seconds is not None):
        p.error("--continue-from requires --score, --render and extension --seconds")
    if a.join_ms is not None and not a.continue_from:
        p.error("--join-ms requires --continue-from")
    if any(t is not None and (not math.isfinite(t) or t < 0)
           for t in (a.join_ms, a.crossfade_ms)):
        p.error("join and crossfade times must be finite and nonnegative")
    if a.transfer_melody and (not (a.cover or a.arrange_from) or a.lyrics):
        p.error("--transfer-melody requires --cover or --arrange-from without --lyrics")
    if not 1 <= a.steps <= 1000:
        p.error("steps must be 1..1000")
    if not a.caption.strip() or any(x is not None and x <= 0 for x in (a.bpm, a.meter)):
        p.error("provide a caption and positive values for BPM and meter")
    if not 1 <= a.max_score_tokens <= 8192 or not 1 <= a.max_tokens <= 15000:
        p.error("invalid token limit")
    if a.seconds is not None and not 0.08 <= a.seconds <= 600:
        p.error("duration must be between 0.08 and 600 seconds")
    return a


def sample(a, tokenizer, stage, prefix, limit, music_prefix=()):
    ids = tokenizer.encode(prefix, add_special_tokens=False).ids
    ids.extend(int(code) + 248077 for code in music_prefix)
    size = len(ids) + limit
    if not ids or size > 32768:
        raise ValueError("prefix and generation must fit the 32768-token context")
    # The trained loop's initial state uses a fixed CPU generator, independent of sampling.
    noise = torch.randn(size, 2048, generator=torch.Generator().manual_seed(42)) / math.sqrt(2048)
    temperature = 0 if a.greedy else (0.7 if stage == "abc" else 1)
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp)/"request", Path(tmp)/"tokens"
        with src.open("wb") as f:
            np.asarray([len(ids), *ids], "<i4").tofile(f)
            noise.numpy().tofile(f)
        subprocess.run([a.bin/"acemusic-lm", a.models/"lm-int8.gguf", src, dst, stage,
                        str(limit), str(a.seed % 2**32), "128", str(temperature)], check=True)
        tokens = np.fromfile(dst, "<i4")
    if stage == "music":
        if not len(tokens):
            raise ValueError("model immediately ended music generation")
        return tokens
    return tokenizer.decode(tokens.tolist(), skip_special_tokens=False)


def plan(a, tokenizer, chat, fields):
    if a.plan:
        meta = yaml.safe_load(a.plan.read_text(encoding="utf-8-sig"))
    else:
        start = f"<think>\nbpm: {fields['bpm']}\n" if fields.get("bpm") else ""
        generated = start + sample(a, tokenizer, "plan", chat + start, 1024)
        (a.out/"planner.txt").write_text(generated, encoding="utf8")
        if "</think>" not in generated:
            raise ValueError("incomplete plan, see planner.txt")
        meta = yaml.safe_load(generated.split("</think>")[0].removeprefix("<think>"))
    if not isinstance(meta, dict):
        raise ValueError("expected a YAML mapping in plan")
    meta.update(fields)
    duration = float(meta.get("duration") or 0)
    if not 0.08 <= duration <= 600:
        raise ValueError("set --seconds between 0.08 and 600")
    meta["duration"] = int(duration) if duration.is_integer() else duration
    if str(meta.get("timesignature")).isdigit():
        meta["timesignature"] = int(meta["timesignature"])
    keys = ("bpm", "caption", "duration", "keyscale", "language", "timesignature")
    body = yaml.safe_dump({k: meta[k] for k in keys if k in meta}, sort_keys=False, allow_unicode=True)
    (a.out/"plan.yaml").write_text(body, encoding="utf8")
    print(body, flush=True)
    return meta, chat + "<think>\n" + body + "</think>"


def main():
    a = options()
    lyrics = a.lyrics.read_text(encoding="utf-8-sig") if a.lyrics else ""
    if bool(a.audio_prefix_tokens) != bool(a.audio_prefix_latents):
        p.error("provide both audio prefix files")
    if a.audio_from and (not a.encoder_dir or not a.encoder_python or a.audio_prefix_tokens):
        p.error("--audio-from requires --encoder-dir and --encoder-python and replaces the prefix files")
    if (a.audio_from or a.audio_prefix_tokens) and (not a.seconds or a.plan_only or a.continue_from):
        p.error("encoded audio continuation requires total --seconds, without --plan-only or --continue-from")
    if a.continue_from and not a.continue_from.is_file():
        raise FileNotFoundError(a.continue_from)
    a.out.mkdir(parents=True, exist_ok=False)
    if a.audio_from:
        from encode_prefix import encode_prefix
        a.audio_prefix_tokens, a.audio_prefix_latents = encode_prefix(a)
    use_cover_duration = a.cover and a.seconds is None
    if a.cover or a.arrange_from:
        a.score = transcribe(a, a.cover or a.arrange_from)
        if a.transcribe_only:
            return
        if a.arrange_from:
            source_duration = json.loads((a.out/"events.json").read_text(encoding="utf8"))["duration_seconds"]
            if a.seconds <= source_duration:
                raise ValueError("--seconds must exceed the duration of the opening WAV")
    elif a.score_prefix:
        a.score = a.score_prefix
    score = a.score.read_text(encoding="utf-8-sig").strip() if a.score else ""
    if a.score and (not score or "<abc>" in score or "</abc>" in score):
        raise ValueError("expected nonempty ABC without wrapper tags")
    fields = score_fields(score)
    if a.edit_score:
        shift, factor = 0, 1.
        if a.key:
            if "keyscale" not in fields:
                raise ValueError("--edit-score requires a major or minor K: field")
            target, target_minor = key_pitch(a.key)
            original, original_minor = key_pitch(fields["keyscale"])
            if target_minor != original_minor:
                raise ValueError("transposition preserves major or minor mode")
            shift = (target - original + 6) % 12 - 6
        if a.bpm is not None:
            if "bpm" not in fields:
                raise ValueError("--edit-score requires a Q: beat-unit tempo")
            factor = a.bpm / fields["bpm"]
            if use_cover_duration:
                a.seconds /= factor
        with tempfile.TemporaryDirectory() as tmp:
            original_score, edited_score = Path(tmp)/"original.abc", Path(tmp)/"edited.abc"
            original_score.write_text(score, encoding="utf8")
            subprocess.run([a.bin/"acemusic-score", original_score, edited_score,
                            str(factor), str(shift)], check=True)
            score = edited_score.read_text(encoding="utf8").strip()
        fields = score_fields(score)
        if a.bpm is not None and abs(fields["bpm"] - a.bpm) > 0.05:
            raise ValueError("the score's beat unit cannot express the requested BPM exactly")
        if a.key:
            a.key = fields["keyscale"]
    overrides = dict(bpm=a.bpm, keyscale=a.key, timesignature=a.meter, duration=a.seconds, language=a.language)
    fields.update({k: v for k, v in overrides.items() if v is not None})
    tokenizer = Tokenizer.from_file(str(a.models/"lm-int8/tokenizer.json"))
    if [tokenizer.token_to_id(s) for s in ("<|00000|>", "<|32767|>", "</think>")] != [248077, 280844, 248069]:
        raise ValueError("unexpected Flash vocabulary")
    chat = chat_prompt(a.caption, lyrics, bool(a.score or a.generate_score))
    meta, prefix = plan(a, tokenizer, chat, fields)
    extend_score = bool(a.arrange_from or a.score_prefix)
    if a.plan_only and not (extend_score or a.generate_score or a.score):
        return
    if a.score or a.generate_score:
        prefix += "\n<abc>\n"
        if a.generate_score or extend_score:
            opening = score + "\n" if extend_score else ""
            if extend_score:
                (a.out/"opening.abc").write_text(opening, encoding="utf8")
            generated = sample(a, tokenizer, "abc", prefix + opening, a.max_score_tokens)
            score = generated.split("</abc>")[0].strip()
            if "</abc>" not in generated:
                (a.out/"partial.abc").write_text(generated, encoding="utf8")
                print("Score budget exhausted. Kept through the last barline.", file=sys.stderr)
            if extend_score or "</abc>" not in generated:
                score = complete_bars(score, suffix=extend_score)
            if not score:
                raise ValueError("model did not generate a usable ABC bar")
            score = opening + score
        (a.out/"score.abc").write_text(score+"\n", encoding="utf8")
        prefix += score + "\n</abc>"
    if a.plan_only:
        return
    prompt, lyric, lang = dit_text(meta, a.caption, lyrics)
    prefix += "\n\n"
    (a.out/"prefix.txt").write_text(prefix, encoding="utf8", newline="\n")
    total_codes = min(math.floor(25*meta["duration"]), a.max_tokens)
    seed_codes = np.empty(0, dtype="<i4")
    seed_latent_path = None
    if a.audio_prefix_tokens:
        seed_codes = np.load(a.audio_prefix_tokens, allow_pickle=False)
        latents = np.load(a.audio_prefix_latents, allow_pickle=False)
        if (seed_codes.ndim != 1 or seed_codes.dtype.kind not in "iu"
                or not 0 < len(seed_codes) < total_codes
                or np.any(seed_codes < 0) or np.any(seed_codes >= 32768)):
            raise ValueError("expected 1-D Flash token IDs with room for new frames")
        if (latents.shape != (len(seed_codes), 128) or latents.dtype.kind != "f"
                or not np.isfinite(latents).all()):
            raise ValueError("expected a finite 128-wide latent row per Flash token")
        seed_codes = seed_codes.astype("<i4")
        seed_latent_path = a.out/"audio-prefix.f32"
        latents = latents.astype("<f4")
        if not np.isfinite(latents).all():
            raise ValueError("audio prefix latents exceed float32 range")
        latents.tofile(seed_latent_path)
    new_codes = sample(a, tokenizer, "music", prefix, total_codes - len(seed_codes), seed_codes)
    codes = np.concatenate((seed_codes, new_codes))
    codes.tofile(a.out/"music.i32")
    print(f"Sampled {len(codes)} music tokens ({len(codes)/25:.2f} s)", flush=True)
    dit = Tokenizer.from_file(str(a.models/"dit/tokenizer/tokenizer.json"))
    info = dict(seed=a.seed, music_frames=len(codes), language=lang, width=2048)
    if len(seed_codes):
        info["audio_prefix_frames"] = len(seed_codes)
    for name, text, size in (("prompt", prompt, 512), ("lyric", lyric, 2048)):
        ids = dit.encode(text, add_special_tokens=False).ids[:size]
        info[name+"_rows"] = len(ids)
        np.asarray(ids, "<i4").tofile(a.out/(name+".i32"))
        (a.out/(name+".txt")).write_text(text, encoding="utf8", newline="\n")
    subprocess.run([a.bin/"acemusic-condition", a.models/"dit.gguf",
                    *(a.out/(name+ext) for ext in (".i32",".f32") for name in ("prompt","lyric")),
                    a.out/"music.i32", a.out/"music.f32"], check=True)
    (a.out/"condition.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    if a.render:
        latent = a.out/"latent.f32"
        flow = [a.bin/"acemusic-flow", a.models/"dit.gguf", a.out, latent,
                str(a.seed % 2**64), str(a.steps), a.solver]
        if seed_latent_path:
            flow.append(seed_latent_path)
        subprocess.run(flow, check=True)
        subprocess.run([a.bin/"acemusic-decode", a.models/"decoder.gguf", latent, a.out/"output.wav"], check=True)
        if a.continue_from:
            joined = a.out/"continuation.wav"
            splice = [a.bin/"acemusic-splice", a.continue_from, a.out/"output.wav",
                      joined, str(a.crossfade_ms)]
            if a.join_ms is not None:
                splice.append(str(a.join_ms))
            subprocess.run(splice, check=True)
            print(joined)
        else:
            print(a.out/"output.wav")


if __name__ == "__main__":
    main()
