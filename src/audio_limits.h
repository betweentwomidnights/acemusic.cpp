#pragma once

namespace acemusic {

// The longest source an audio continuation encodes. The music tokenizer reads the whole
// clip in one pass, so its time and memory grow with length (about 4 GB here).
constexpr int max_source_seconds = 240;

} // namespace acemusic
