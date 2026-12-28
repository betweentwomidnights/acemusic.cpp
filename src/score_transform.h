// The score editor's quick edits: text in, text out. Each throws
// std::invalid_argument when the score or the request is not one it can edit.
#pragma once
#include <string>

namespace acemusic {
std::string scale_abc_tempo(const std::string& score, double factor);
std::string transpose_abc(const std::string& score, int semitones);
std::string rephrase_abc_6_8(const std::string& score);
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
