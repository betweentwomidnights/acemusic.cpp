"""Exercise native score editing and cross-rate WAV joins without checkpoints."""
import array
from pathlib import Path
import subprocess
import sys
import tempfile
import wave


def make_wav(path, rate, sample, frames):
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", ""))
        output.writeframes(array.array("h", [sample] * frames).tobytes())


with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    source, edited = root/"input.abc", root/"edited.abc"
    source.write_text('X:1\nM:4/4\nL:1/16\nQ:1/4=118\nK:Cm\n'
                      'V: Vocal\n"Cm"z16|\nV: Ins\n=C4^D4=G8|\n')
    subprocess.run([sys.argv[1], source, edited, str(112/118), "2"], check=True)
    result = edited.read_text()
    assert "Q:1/4=112" in result
    assert "K:Dm" in result
    assert '"Dm"z16|' in result
    assert "=D4=F4=A8|" in result

    source, tail, joined = (root/name for name in ("source.wav", "tail.wav", "joined.wav"))
    make_wav(source, 44100, 10000, 4410)
    make_wav(tail, 48000, -10000, 4800)
    subprocess.run([sys.argv[2], source, tail, joined, "10", "50"], check=True)
    with wave.open(str(joined)) as output:
        assert output.getframerate() == 48000
        assert output.getnframes() == 2400 - 480 + 4800
        pcm = array.array("h", output.readframes(output.getnframes()))
    assert 9998 <= pcm[0] <= 10000 and -10000 <= pcm[-1] <= -9998
    assert pcm[1919] > pcm[1920] > pcm[2159] > pcm[2399] > pcm[2400]

    restored = root/"restored.wav"
    subprocess.run([sys.argv[2], "--restore", source, tail, restored, "10", "50"], check=True)
    with wave.open(str(restored), "rb") as output:
        assert output.getframerate() == 48000
        assert output.getnframes() == 4800
        pcm = array.array("h", output.readframes(output.getnframes()))
    assert 9990 <= pcm[100] <= 10010
    assert abs(pcm[1919] - pcm[1920]) < 20
    assert pcm[1920] > pcm[2159] > pcm[2399]
    assert -10000 <= pcm[2400] <= -9998 and pcm[-1] == pcm[2400]

    # Gain match scales the restored source to the render's level over the restored span.
    quiet = root/"quiet.wav"
    make_wav(quiet, 48000, -5000, 4800)
    for flags, level in (([], 5000), (["--no-gain-match"], 10000)):
        subprocess.run([sys.argv[2], "--restore", source, quiet, restored, "10", "50", *flags], check=True)
        with wave.open(str(restored), "rb") as output:
            pcm = array.array("h", output.readframes(output.getnframes()))
        assert level - 10 <= pcm[100] <= level + 10, (flags, pcm[100])
        assert -5000 <= pcm[2400] <= -4998
