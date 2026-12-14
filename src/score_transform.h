#pragma once
#include <string>

namespace acemusic {
std::string scale_abc_tempo(const std::string& score, double factor);
std::string transpose_abc(const std::string& score, int semitones);
}
