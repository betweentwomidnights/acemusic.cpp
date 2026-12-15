"""Score metadata and prompt regression checks. Requires only Python."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
from conditions import chat_prompt, complete_bars, dit_text, score_fields

abc = 'X:1\nM:6/8\nQ:3/8=70\nK:Bbm\nV: Ins\n"Bb"AGF FED|A % |'
meta = score_fields(abc)
assert meta == {"timesignature": 6, "bpm": 105, "keyscale": "B♭ minor"}
assert complete_bars(abc).endswith("FED|")
assert not complete_bars('K:Dm\n% abc |\n"G|A" A')
assert "use_abc: true<|im_end|>" in chat_prompt("Trio", "", True)
assert "# Lyric\n[Instrumental]\n" in chat_prompt("Trio", "[Intro]", False)
prompt, lyric, lang = dit_text(dict(meta, duration=8.2), "Jazz", "")
assert "- duration: 9 seconds\n<|endoftext|>\n" in prompt
assert lang == "zxx" and lyric.startswith("# Languages\nzxx\n")
assert dit_text(dict(meta, duration=4, language="es"), "Jazz", "hola")[2] == "es"

assert complete_bars('V: Ins\n"Cm"=C16|G % |', suffix=True).endswith('=C16|')
assert not complete_bars('V: Ins\n% outro |', suffix=True)

# YuE2 opens with a pickup bar under M:1/4, then sets 4/4 in each voice.
pickup = ('X:1\nM:1/4\nL:1/16\nQ:1/4=88\nV: Vocal clef=treble\nV: Ins clef=treble\nK:Gm\n'
          'V: Vocal\n"Gm"z4|\nV: Ins\n=G2=G2|\nV: Vocal\nM:4/4\n"Gm"z8"A#"z8|"Cm"z8"F"z8|\n'
          'V: Ins\nM:4/4\n=G2=G2z=F=G2^A2^A2z=G^A2|=c2=c2z4=F2=F2=F4|\n')
assert score_fields(pickup) == {"timesignature": 4, "bpm": 88, "keyscale": "G minor"}
assert score_fields("M:3/4\nK:C\nCDE|") == {"timesignature": 3, "keyscale": "C major"}
