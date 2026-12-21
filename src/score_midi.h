// Standard MIDI from the native two-voice ABC, one file per lane.
#pragma once

#include <string>

namespace acemusic {

struct ScoreMidi {
    std::string transcription;  // both melody lanes and the chords
    std::string melody;         // both melody lanes
    std::string vocal;
    std::string instrumental;
    std::string chords;         // empty when the score has no chord symbols
};

// Throws std::invalid_argument when the score is outside the dialect.
ScoreMidi score_midi(const std::string & abc);

} // namespace acemusic
