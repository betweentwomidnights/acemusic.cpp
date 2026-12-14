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
from conditions import chat_prompt, complete_bars, dit_text, score_fields


def options():
    p = argparse.ArgumentParser(description=__doc__, epilog="ACE Music https://acemusic.ai")
    p.add_argument("caption")
    p.add_argument("--lyrics", type=Path)
    p.add_argument("--language")
    p.add_argument("--bpm", type=int)
    p.add_argument("--key")
    p.add_argument("--meter", type=int, help="beats per bar")
    p.add_argument("--seconds", type=float)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--plan", type=Path, help="reuse a plan YAML file")
    abc = p.add_mutually_exclusive_group()
    abc.add_argument("--score", type=Path, help="ABC file without wrapper tags")
    abc.add_argument("--cover", type=Path, help="transcribe a local WAV to an editable score using YuE2")
    p.add_argument("--yue2-bin", type=Path, help="folder containing yue2-transcribe and yue2-generate")
    p.add_argument("--transcription-model", type=Path, help="SheetSage2 MERT2 GGUF")
    p.add_argument("--transfer-melody", action="store_true", help="move vocal notes to the instrumental lane with YuE2")
    abc.add_argument("--generate-score", action="store_true")
    p.add_argument("--max-score-tokens", type=int, default=8192)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--render", action="store_true", help="run flow and decode to output.wav")
    p.add_argument("--solver", choices=["ab3", "euler"], default="ab3")
    p.add_argument("--steps", type=int, default=15, help="solver intervals per window")
    p.add_argument("--max-tokens", type=int, default=15000, help="music sampling ceiling")
    p.add_argument("--bin", type=Path, default=Path("build/bin/Release" if sys.platform=="win32" else "build/bin"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if a.transfer_melody and (not a.cover or a.lyrics):
        p.error("--transfer-melody requires --cover without --lyrics")
    if not 1 <= a.steps <= 1000:
        p.error("steps must be 1..1000")
    if not a.caption.strip() or any(x is not None and x <= 0 for x in (a.bpm, a.meter)):
        p.error("provide a caption and positive values for BPM and meter")
    if not 1 <= a.max_score_tokens <= 8192 or not 1 <= a.max_tokens <= 15000:
        p.error("invalid token limit")
    if a.seconds is not None and not 0.08 <= a.seconds <= 600:
        p.error("duration must be between 0.08 and 600 seconds")
    return a


def sample(a, tokenizer, stage, prefix, limit):
    ids = tokenizer.encode(prefix, add_special_tokens=False).ids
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
    a.out.mkdir(parents=True, exist_ok=False)
    if a.cover:
        a.score = transcribe(a)
    score = a.score.read_text(encoding="utf-8-sig").strip() if a.score else ""
    if a.score and (not score or "<abc>" in score or "</abc>" in score):
        raise ValueError("expected nonempty ABC without wrapper tags")
    fields = score_fields(score)
    overrides = dict(bpm=a.bpm, keyscale=a.key, timesignature=a.meter, duration=a.seconds, language=a.language)
    fields.update({k: v for k, v in overrides.items() if v is not None})
    tokenizer = Tokenizer.from_file(str(a.models/"lm-int8/tokenizer.json"))
    if [tokenizer.token_to_id(s) for s in ("<|00000|>", "<|32767|>", "</think>")] != [248077, 280844, 248069]:
        raise ValueError("unexpected Flash vocabulary")
    chat = chat_prompt(a.caption, lyrics, bool(a.score or a.generate_score))
    meta, prefix = plan(a, tokenizer, chat, fields)
    if a.plan_only:
        return
    prompt, lyric, lang = dit_text(meta, a.caption, lyrics)
    if a.score or a.generate_score:
        prefix += "\n<abc>\n"
        if a.generate_score:
            generated = sample(a, tokenizer, "abc", prefix, a.max_score_tokens)
            score = generated.split("</abc>")[0].strip()
            if "</abc>" not in generated:
                (a.out/"partial.abc").write_text(generated, encoding="utf8")
                score = complete_bars(generated)
                print("Score budget exhausted. Kept through the last barline.", file=sys.stderr)
            if not score:
                raise ValueError("no usable ABC score")
        (a.out/"score.abc").write_text(score+"\n", encoding="utf8")
        prefix += score + "\n</abc>"
    prefix += "\n\n"
    (a.out/"prefix.txt").write_text(prefix, encoding="utf8", newline="\n")
    codes = sample(a, tokenizer, "music", prefix, min(math.floor(25*meta["duration"]), a.max_tokens))
    codes.tofile(a.out/"music.i32")
    print(f"Sampled {len(codes)} music tokens ({len(codes)/25:.2f} s)", flush=True)
    dit = Tokenizer.from_file(str(a.models/"dit/tokenizer/tokenizer.json"))
    info = dict(seed=a.seed, music_frames=len(codes), language=lang, width=2048)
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
        subprocess.run([a.bin/"acemusic-flow", a.models/"dit.gguf", a.out, latent,
                        str(a.seed % 2**64), str(a.steps), a.solver], check=True)
        subprocess.run([a.bin/"acemusic-decode", a.models/"decoder.gguf", latent, a.out/"output.wav"], check=True)
        print(a.out/"output.wav")


if __name__ == "__main__":
    main()
