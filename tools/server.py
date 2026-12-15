"""Local job server for the Flash generation driver."""
import argparse
import base64
import binascii
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import signal
import secrets
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import parse_qs, urlsplit
import uuid
import wave


ROUTES = {"/generate", "/plan", "/cover", "/continue", "/transcribe"}
MAX_BODY = 64 * 1024 * 1024
MAX_JOBS = 8


def text_field(payload, name, maximum=32768):
    value = payload.get(name, "")
    if not isinstance(value, str) or len(value) > maximum:
        raise ValueError(f"invalid {name}")
    return value


def binary_field(payload, name):
    try:
        return base64.b64decode(text_field(payload, name, MAX_BODY), validate=True)
    except binascii.Error as error:
        raise ValueError(f"invalid base64 in {name}") from error


@dataclass
class Job:
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: str = "queued"
    stage: str = "queued"
    progress: float = 0.0
    cancelled: bool = False
    process: subprocess.Popen = None
    result: dict = field(default_factory=dict)
    finished: float = 0.0

    def response(self):
        return dict(success=self.status not in {"failed", "cancelled"}, session_id=self.id,
                    status=self.status, stage=self.stage, progress=self.progress, step=0,
                    total_steps=0, generation_in_progress=not self.finished,
                    transform_in_progress=False, **self.result)


def stop_process(process):
    if not process or process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


class Runtime:
    def __init__(self, args):
        self.args = args
        self.jobs = {}
        self.lock = threading.Lock()
        self.worker = ThreadPoolExecutor(max_workers=1)

    def submit(self, route, payload):
        job = Job()
        with self.lock:
            cutoff = time.monotonic() - 600
            expired = [key for key, value in self.jobs.items() if 0 < value.finished < cutoff]
            for key in expired:
                del self.jobs[key]
            if len(self.jobs) >= MAX_JOBS:
                return None
            self.jobs[job.id] = job
            self.worker.submit(self.run, job, route, payload)
            return job.response()

    def cancel(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            if job and not job.finished:
                job.cancelled = True
            process = job.process if job else None
        stop_process(process)
        return job is not None

    def command(self, route, payload, root):
        caption = next((value for name in ("style", "caption", "prompt", "tags")
                        if (value := text_field(payload, name, 4096))), "")
        if route == "/transcribe":
            caption = "Transcribe audio"
        if not caption.strip():
            raise ValueError("prompt is required")
        output = root / "render"
        cmd = [sys.executable, Path(__file__).with_name("generate.py"), "--models", self.args.models,
               "--bin", self.args.bin, "--out", output]
        cmd.append({"/plan": "--plan-only", "/transcribe": "--transcribe-only"}.get(route, "--render"))
        if payload.get("seed") == -1:
            payload["seed"] = secrets.randbits(32)
        pcm = binary_field(payload, "audio_data") if route in {"/cover", "/continue", "/transcribe"} else b""
        for name, option in (("duration", "--seconds"), ("seed", "--seed"),
                             ("bpm", "--bpm"), ("steps", "--steps"), ("meter", "--meter")):
            if name not in payload:
                continue
            value = payload[name]
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"invalid {name}")
            if name != "duration" and (type(value) is not int or abs(value) >= 2**63):
                raise ValueError(f"invalid {name}")
            cmd += [option, str(value)]
        if "duration" not in payload and route in {"/generate", "/continue"}:
            bars = payload.get("target_bars", 0)
            if type(bars) is not int or not 0 <= bars <= 256:
                raise ValueError("target_bars must be an integer from 0 to 256")
            if bars:
                bpm = payload.get("bpm", 120)
                meter = payload.get("meter", 4)
                if bpm <= 0 or meter <= 0:
                    raise ValueError("BPM and meter must be positive")
                cmd.extend(["--seconds", str(min(600, bars * meter * 60 / bpm))])
            elif route == "/generate":
                cmd.extend(["--seconds", "30"])
            elif pcm:
                extra = payload.get("continuation_bars", 0)
                if type(extra) is not int or not 0 <= extra <= 256:
                    raise ValueError("continuation_bars must be an integer from 0 to 256")
                with wave.open(io.BytesIO(pcm), "rb") as wav:
                    seconds = wav.getnframes() / wav.getframerate()
                bpm, meter = payload.get("bpm", 120), payload.get("meter", 4)
                if bpm <= 0 or meter <= 0:
                    raise ValueError("BPM and meter must be positive")
                cmd.extend(["--seconds", str(min(600, seconds + (extra or 8) * meter * 60 / bpm))])
            else:
                raise ValueError("encoded continuation requires total duration")
        for name in ("key", "language"):
            value = text_field(payload, name, 64)
            if value:
                cmd.extend(["--" + name, value])
        if payload.get("edit_score") is True:
            cmd.append("--edit-score")
        method = text_field(payload, "continuation_method", 16)
        if not method:
            method = "audio" if payload.get("use_continuation_adapter") is True else "score"
        if method == "audio_prefix":
            method = "audio"
        if route == "/continue" and method not in {"score", "audio"}:
            raise ValueError("unknown continuation_method")
        if route in {"/cover", "/transcribe"} or (route == "/continue" and method == "score"):
            if len(pcm) < 12 or pcm[:4] != b"RIFF" or pcm[8:12] != b"WAVE":
                raise ValueError("audio_data must be a base64 RIFF WAV")
            source = root / "source.wav"
            source.write_bytes(pcm)
            cmd.extend(["--arrange-from" if route == "/continue" else "--cover", source])
            if payload.get("transfer_melody") is True:
                cmd.append("--transfer-melody")
            for value, option in ((self.args.transcription_model, "--transcription-model"),
                                  (self.args.yue2_bin, "--yue2-bin")):
                if value:
                    cmd.extend([option, value])
        elif route == "/continue" and payload.get("audio_data"):
            if not self.args.encoder_dir or not self.args.encoder_python:
                raise ValueError("raw audio continuation requires configured encoders; submit encoded prefixes or use score mode")
            if len(pcm) < 12 or pcm[:4] != b"RIFF" or pcm[8:12] != b"WAVE":
                raise ValueError("audio_data must be a base64 RIFF WAV")
            source = root / "source.wav"
            source.write_bytes(pcm)
            cmd.extend(["--audio-from", source, "--encoder-dir", self.args.encoder_dir,
                        "--encoder-python", self.args.encoder_python])
        elif route == "/continue":
            for name, option in (("audio_prefix_tokens", "--audio-prefix-tokens"),
                                 ("audio_prefix_latents", "--audio-prefix-latents")):
                data = binary_field(payload, name)
                if not data.startswith(b"\x93NUMPY"):
                    raise ValueError(f"{name} must be base64 NumPy data")
                path = root / (name + ".npy")
                path.write_bytes(data)
                cmd.extend([option, path])
        abc, opening = text_field(payload, "abc"), text_field(payload, "abc_prefix")
        if abc and opening:
            raise ValueError("choose abc or abc_prefix")
        if abc or opening:
            if route in {"/cover", "/transcribe"} or (route == "/continue" and method == "score"):
                raise ValueError("this route transcribes its own opening")
            path = root / "score.abc"
            path.write_text(abc or opening, encoding="utf8")
            cmd.extend(["--score" if abc else "--score-prefix", path])
        elif payload.get("generate_score") is True or route == "/plan":
            cmd.append("--generate-score")
        lyrics = text_field(payload, "lyrics", 16384)
        if lyrics and payload.get("instrumental") is not True:
            path = root / "lyrics.txt"
            path.write_text(lyrics, encoding="utf8")
            cmd.extend(["--lyrics", path])
        # The caption is positional and may itself start with a hyphen.
        return cmd + ["--", caption], output

    def run(self, job, route, payload):
        result = {}
        try:
            with tempfile.TemporaryDirectory(prefix="acemusic-") as tmp:
                root = Path(tmp)
                cmd, output = self.command(route, payload, root)
                with self.lock:
                    if job.cancelled:
                        return
                    job.status, job.stage = "running", "planning"
                    options = {"start_new_session": True} if os.name != "nt" else {}
                    job.process = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                                   stderr=subprocess.STDOUT, **options)
                last = []
                for raw in job.process.stdout:
                    line = raw.decode("utf8", errors="replace").strip()
                    if line:
                        last = (last + [line])[-6:]
                    with self.lock:
                        if "Sampled " in line:
                            job.stage, job.progress = "conditioning", 0.45
                        elif "[flow]" in line:
                            job.stage, job.progress = "flow", 0.65
                        elif "[decoder]" in line:
                            job.stage, job.progress = "decode", 0.9
                if job.process.wait() != 0:
                    raise RuntimeError("\n".join(last) or "generation driver failed")
                score = output / "score.abc"
                result["abc"] = score.read_text(encoding="utf8") if score.is_file() else ""
                result["meta"] = {"seed": payload.get("seed", 42)}
                if route == "/transcribe":
                    result["abc"] = (output / "transcription.abc").read_text(encoding="utf8")
                    events = json.loads((output / "events.json").read_text(encoding="utf8"))
                    result["events"] = events
                    result["duration"] = events["duration_seconds"]
                    result["midi_data"] = base64.b64encode(
                        (output / "transcription.mid").read_bytes()).decode("ascii")
                elif route != "/plan":
                    audio = output / "output.wav"
                    with wave.open(str(audio), "rb") as wav:
                        result["meta"].update(duration=wav.getnframes() / wav.getframerate(),
                                              sample_rate=wav.getframerate(), channels=wav.getnchannels())
                    result.update(audio_data=base64.b64encode(audio.read_bytes()).decode("ascii"),
                                  audio_format="wav")
                else:
                    result["plan_yaml"] = (output / "plan.yaml").read_text(encoding="utf8")
        except Exception as error:
            result = {"error": str(error)[:4096]}
        finally:
            with self.lock:
                job.process = None
                if job.cancelled:
                    job.status, job.result = "cancelled", {"error": "cancelled"}
                elif "error" in result:
                    job.status, job.result = "failed", result
                else:
                    job.status, job.result, job.progress = "completed", result, 1.0
                job.stage = job.status
                job.finished = time.monotonic()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    @property
    def runtime(self):
        return self.server.runtime

    def reply(self, status, body):
        data = json.dumps(body, ensure_ascii=False).encode("utf8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/health":
            self.reply(200, {"success": True, "status": "ok"})
            return
        if url.path == "/props":
            self.reply(200, {"success": True, "model": "ACE Music V1 Flash",
                             "sample_rate": 48000, "channels": 2, "audio_formats": ["wav"],
                             "routes": sorted(ROUTES),
                             "continuation_methods": ["score", "audio"] if self.runtime.args.encoder_dir
                                                     else ["score", "audio_prefix"]})
            return
        if url.path.startswith("/poll_status/"):
            job_id = url.path.rsplit("/", 1)[-1]
            with self.runtime.lock:
                job = self.runtime.jobs.get(job_id)
                result = job.response() if job else None
                if job and job.finished and parse_qs(url.query).get("consume") == ["1"]:
                    del self.runtime.jobs[job_id]
            if result is not None:
                self.reply(200, result)
                return
        self.reply(404, {"success": False, "error": "unknown route or session"})

    def do_POST(self):
        if self.path.startswith("/cancel/"):
            found = self.runtime.cancel(self.path.rsplit("/", 1)[-1])
            self.reply(200 if found else 404, {"success": found})
            return
        if self.path not in ROUTES:
            self.reply(404, {"success": False, "error": "unknown route"})
            return
        if self.headers.get_content_type() != "application/json":
            self.reply(415, {"success": False, "error": "send application/json"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                self.reply(413, {"success": False, "error": "invalid or oversized request"})
                return
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("expected a JSON object")
            result = self.runtime.submit(self.path, payload)
        except (ValueError, UnicodeError, TimeoutError) as error:
            self.reply(400, {"success": False, "error": str(error)})
            return
        self.reply(200 if result else 429, result or {"success": False, "error": "job queue full"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    package = Path(__file__).resolve().parents[1]
    default_bin = package / "bin"
    if not default_bin.is_dir():
        default_bin = package / ("build/bin/Release" if os.name == "nt" else "build/bin")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8087, type=int)
    parser.add_argument("--models", type=Path, default=package / "models")
    parser.add_argument("--bin", type=Path, default=default_bin)
    parser.add_argument("--yue2-bin", type=Path)
    parser.add_argument("--transcription-model", type=Path)
    parser.add_argument("--encoder-dir", type=Path)
    parser.add_argument("--encoder-python", type=Path)
    args = parser.parse_args()
    if bool(args.encoder_dir) != bool(args.encoder_python):
        parser.error("provide both --encoder-dir and --encoder-python")
    if args.encoder_dir:
        args.encoder_dir = args.encoder_dir.resolve()
        args.encoder_python = args.encoder_python.absolute()

    runtime = Runtime(args)
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.runtime = runtime
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            with runtime.lock:
                jobs = list(runtime.jobs)
            for job in jobs:
                runtime.cancel(job)
            runtime.worker.shutdown()


if __name__ == "__main__":
    main()
