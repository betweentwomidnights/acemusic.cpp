"""Flash chat, score and DiT text formatting."""
import math
import re

INSTRUCTION = "Generate audio semantic tokens based on the given conditions:"


def score_fields(score):
    """Read simple ABC headers. Q denotes a beat unit, whereas Flash uses quarter notes."""
    values = {}
    meter = re.search(r"^M:[ \t]*(\d+)/(\d+)[ \t]*$", score, re.M)
    key = re.search(r"^K:[ \t]*([A-G])([b#]?)(m|min|minor|maj|major)?[ \t]*$", score, re.M)
    tempo = re.search(r"^Q:[ \t]*(\d+)/(\d+)[ \t]*=[ \t]*(\d+(?:\.\d+)?)[ \t]*$", score, re.M)
    if meter:
        values["timesignature"] = int(meter[1])
    if key:
        mode = "minor" if key[3] in ("m", "min", "minor") else "major"
        values["keyscale"] = key[1] + key[2].replace("b", "♭") + " " + mode
    if tempo:
        if min(float(v) for v in tempo.groups()) <= 0:
            raise ValueError("invalid ABC tempo")
        bpm = float(tempo[3])*4*int(tempo[1])/int(tempo[2])
        values["bpm"] = int(bpm) if bpm.is_integer() else round(bpm, 1)
    return values


def key_pitch(key):
    match = re.fullmatch(r"([A-Ga-g])([#♯b♭]?)\s*(major|maj|minor|min|m)?", key.strip())
    if not match:
        raise ValueError("expected a major or minor key such as D minor or B♭ major")
    note, accidental, mode = match.groups()
    pitch = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)[note.upper()]
    pitch += 1 if accidental in ("#", "♯") else -1 if accidental in ("b", "♭") else 0
    return pitch % 12, mode in ("minor", "min", "m")


def complete_bars(score, *, suffix=False):
    """Truncate at the last music barline outside comments and annotations."""
    start = 0
    if not suffix:
        key = re.search(r"^K:.*\n", score, re.M)
        if not key:
            return ""
        start = key.end()
    music = re.sub(r'^[ \t]*[A-Za-z]:.*$|"[^"\n]*"|%.*$',
                   lambda match: " "*len(match[0]), score[start:], flags=re.M)
    bars = list(re.finditer(r":?\|[\]|:]?", music))
    if not bars or not re.search("[A-Ga-gzZ]", music[:bars[-1].end()]):
        return ""
    return score[:start + bars[-1].end()]


def chat_prompt(caption, lyrics, abc):
    normalized = "\n".join(line.strip() for line in lyrics.splitlines())
    if not re.sub(r"\[[^\]]*\]", "", normalized).strip():
        normalized = "[Instrumental]"
    user = f"# Caption\n{caption.strip()}\n\n# Lyric\n{normalized}\n"[:4096]
    return (f"<|im_start|>system\n# Instruction\n{INSTRUCTION}<|im_end|>\n"
            f"<|im_start|>user\n{user}\n\n# Reference\nnone\nuse_abc: {str(abc).lower()}"
            "<|im_end|>\n<|im_start|>assistant\n")


def dit_text(meta, caption, lyrics):
    lang = str(meta.get("language") or "").split(",")[0].strip()
    if not re.sub(r"\[[^\]]*\]", "", lyrics).strip():
        lang = "zxx"
    elif lang in ("", "unknown", "und", "zxx", "N/A"):
        raise ValueError("supply --language for lyrics with no planned language")
    meter = str(meta.get("timesignature") or "N/A").replace("time signature", "").strip()
    prompt = (f"# Instruction\n{INSTRUCTION}\n\n# Caption\n{meta.get('caption') or caption}\n\n"
              f"# Metas\n- bpm: {meta.get('bpm') or 'N/A'}\n- timesignature: {meter}\n"
              f"- keyscale: {meta.get('keyscale') or 'N/A'}\n- duration: {math.ceil(meta['duration'])} seconds\n"
              "<|endoftext|>\n")
    lyric = f"# Languages\n{lang}\n\n# Lyric\n{lyrics}<|endoftext|>\n"
    return prompt, lyric, lang
