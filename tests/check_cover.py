"""Offline cover handoff and model selection checks, without weights or a GPU."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from cover import transcribe
from model_artifacts import build_download_plan


def run(cmd, check):
    assert check
    if "transcribe" in cmd[0].name:
        assert "--full" in cmd and cmd[cmd.index("--audio")+1] == args.cover
        cmd[cmd.index("--output")+1].write_text("M:4/4\nK:Cm\n")
        cmd[cmd.index("--events")+1].write_text('{"duration_seconds": 31.125}')
        cmd[cmd.index("--midi")+1].touch()
    else:
        assert "--plan-only" in cmd and "--instrumental" in cmd
        assert cmd[cmd.index("--abc")+1] == args.out/"transcription.abc"
        cmd[cmd.index("--score-output")+1].write_text("K:Cm\nV: Ins\nC4|")


with tempfile.TemporaryDirectory() as tmp, patch("cover.subprocess.run", side_effect=run):
    root = Path(tmp)
    args = SimpleNamespace(cover=root/"source clip.wav", out=root, models=root, transcription_model=root/"test.gguf",
                           yue2_bin=root, seconds=None, transfer_melody=False, caption="solo piano")
    args.cover.touch()
    args.transcription_model.touch()
    assert transcribe(args) == root/"transcription.abc"
    assert args.seconds == 31.125 and (root/"transcription.mid").exists()
    args.transfer_melody = True
    args.seconds = 8
    assert transcribe(args) == root/"instrumental.abc"
    assert args.seconds == 8

repo, files = build_download_plan(stages=["lm", "lm", "dit"])
assert repo == "thepatch/ACE-Music-V1-Flash-GGUF"
assert files.count("lm-int8.gguf") == 1 and "decoder.gguf" not in files
assert {"NOTICE", "LICENSE", "lm-int8/tokenizer.json", "dit/tokenizer/tokenizer.json"} <= set(files)
