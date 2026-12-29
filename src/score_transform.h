// The score editor's quick edits: text in, text out. Each throws
// std::invalid_argument when the score or the request is not one it can edit.
#pragma once
#include <string>

namespace acemusic {
std::string scale_abc_tempo(const std::string& score, double factor);
std::string transpose_abc(const std::string& score, int semitones);
// Rephrase a 4/4 or 3/4 score in 6/8, or a 6/8 one in 4/4, over the same length.
// 3/4 becomes 4/4 at the same tempo, by holding the last beat twice as long.
std::string rephrase_abc_6_8(const std::string& score);
std::string rephrase_abc_4_4(const std::string& score);
// Rephrase a 4/4, 3/4 or 6/8 score in 7/8, squeezing or stretching the last beat
// of each bar. When the notes already repeat in seven, as in a song in 7/8 that
// was transcribed in 3/4 or 4/4, only the barlines move. Each bar is written as
// 4/4 then 3/4 at twice the tempo, a whole number, and Ins becomes a 2+2+3
// backing part.
std::string rephrase_abc_7_8(const std::string& score);
// A score in seven, however it is written, in 4/4 with its last eighth held for
// a beat. Any other score comes back as it is.
std::string sevens_to_4_4(const std::string& score);
// Turns Ins into a backing part that marks the two beats of a 6/8 score.
std::string backing_abc_6_8(const std::string& score);
// Moves the Vocal lane's notes into Ins, trimming Ins around them.
std::string move_abc_melody_to_instrument(const std::string& score);
std::string swap_abc_lanes(const std::string& score);
std::string drop_abc_chords(const std::string& score);
// The whole bars `seconds` of audio covers. A render stops at its duration
// limit, and the planned score can run far past that.
std::string trim_abc(const std::string& score, double seconds);

struct ScoreSummary { size_t bars = 0; double bpm = 0; };
ScoreSummary summarize_abc(const std::string& score);
}
