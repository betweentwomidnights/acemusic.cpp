"""Local WAV to Flash ABC handoff through YuE2's native SheetSage2 tools."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def executable(name, directory):
    filename = name + (".exe" if sys.platform == "win32" else "")
    if directory:
        return Path(directory)/filename
    found = shutil.which(filename)
    if found:
        return Path(found)
    sibling = Path(__file__).resolve().parents[2]/"yue2.cpp"
    for build in ("build-cuda", "build", "build-metal", "build-vulkan"):
        for subdir in ("bin/Release", "bin"):
            candidate = sibling/build/subdir/filename
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"Cannot locate {name}. Supply --yue2-bin.")


def transcribe(a, audio=None):
    audio = a.cover if audio is None else audio
    if not audio.is_file():
        raise FileNotFoundError(audio)
    root = Path(os.environ.get("YUE2_MODELS_DIR") or Path(__file__).resolve().parents[2]/"yue2.cpp/models")
    model = a.transcription_model
    if model is None:
        options = (root/"sheetsage2-mert2-f16.gguf", root/"sheetsage2-mert2-0.7B-v1.0-F16.gguf",
                   a.models/"sheetsage2-mert2-f16.gguf", a.models/"sheetsage2-mert2-0.7B-v1.0-F16.gguf")
        model = next((p for p in options if p.is_file()), None)
    if not model or not model.is_file():
        raise FileNotFoundError("Supply --transcription-model with the SheetSage2 GGUF from YuE2")
    abc, events = a.out/"transcription.abc", a.out/"events.json"
    subprocess.run([executable("yue2-transcribe", a.yue2_bin), "--model", model, "--audio", audio,
                    "--output", abc, "--full", "--events", events, "--midi", a.out/"transcription.mid"], check=True)
    metadata = json.loads(events.read_text(encoding="utf8"))
    if a.seconds is None:
        a.seconds = float(metadata["duration_seconds"])
        if not 0.08 <= a.seconds <= 600:
            raise ValueError("provide a cover of 0.08 to 600 seconds")
    if a.transfer_melody:
        transferred = a.out/"instrumental.abc"
        subprocess.run([executable("yue2-generate", a.yue2_bin), "--models-dir", root,
                        "--instrumental", "--plan-only", "--abc", abc, "--prompt", a.caption,
                        "--score-output", transferred], check=True)
        abc = transferred
    return abc
