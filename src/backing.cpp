// Edits that write a backing part. ACE Music tends to play an unusual meter in
// 4/4 unless something in the score marks its beats, so these put a bass line
// in the Ins voice: the chord's low root where a group of eighths starts, and
// the octave above on the rest.
#include "abc_score.h"
#include "score_transform.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace acemusic {
namespace {

using Tick = std::uint64_t;
constexpr Tick whole = abc::kWholeTicks;
constexpr std::size_t max_bars = 4096;

struct Bar {
    Tick begin = 0, end = 0;
    std::string meter;
    std::string keys[2];  // at its start, for Vocal and Ins
};

// A score as bars and timed events, to be written out again.
struct Piece {
    std::vector<std::string> header;  // the lines above the voices
    std::vector<Bar> bars;
    std::vector<abc::Span> notes[2];
    std::vector<abc::Mark> marks[2];
    std::vector<abc::Mark> sections;  // the ones below the header
    std::string key;
};

Piece read_piece(const std::string& score, std::size_t limit) {
    Piece piece;
    bool in_body = false;
    int fields = 0;
    std::size_t header_sections = 0;
    for (const auto& raw : abc::split_lines(score)) {
        const auto line = abc::trim(raw);
        in_body = in_body || line == "V: Vocal" || line == "V: Ins";
        const bool tempo_or_unit = line.rfind("Q:", 0) == 0 || line.rfind("L:", 0) == 0;
        if (in_body) {
            if (tempo_or_unit || line.rfind("w:", 0) == 0)
                throw std::invalid_argument("this edit needs one tempo, one ABC unit length and no w: lyric lines");
            continue;
        }
        fields += tempo_or_unit || line.rfind("M:", 0) == 0;
        header_sections += line.size() > 1 && line[0] == '%' && !abc::trim(line.substr(1)).empty();
        piece.header.push_back(raw);
    }
    if (fields != 3) throw std::invalid_argument("the score needs one each of the M:, L: and Q: headers");

    const auto parsed = abc::parse(score, limit);
    piece.key = parsed.keys.front().text;
    piece.sections.assign(parsed.sections.begin() + static_cast<std::ptrdiff_t>(header_sections), parsed.sections.end());
    for (int lane = 0; lane < 2; ++lane) {
        const auto& voice = parsed.voices[static_cast<std::size_t>(lane)];
        piece.notes[lane] = voice.notes;
        std::size_t bar = 0;
        for (const auto& segment : voice.segments) {
            piece.marks[lane].insert(piece.marks[lane].end(), segment.marks.begin(), segment.marks.end());
            for (const auto end : segment.bar_ends) {
                if (lane == 0) piece.bars.push_back({bar ? piece.bars[bar - 1].end : 0, end, "", {}});
                if (bar >= piece.bars.size() || piece.bars[bar].end != end)
                    throw std::invalid_argument("align the Vocal and Ins barlines first");
                piece.bars[bar++].keys[lane] = segment.key;
            }
        }
        for (const auto& mark : piece.marks[lane])
            if (mark.text.rfind("[Q:", 0) == 0 || mark.text.rfind("[L:", 0) == 0)
                throw std::invalid_argument("this edit needs one tempo and one ABC unit length");
    }
    auto meter = parsed.meters.begin();
    for (auto& bar : piece.bars) {
        while (std::next(meter) != parsed.meters.end() && std::next(meter)->tick <= bar.begin) ++meter;
        bar.meter = std::to_string(meter->numerator) + "/" + std::to_string(meter->denominator);
    }
    return piece;
}

std::string write_piece(const Piece& piece) {
    // The coarsest unit every event sits on, a sixteenth at most.
    Tick unit = whole / 16;
    for (int lane = 0; lane < 2; ++lane) {
        for (const auto& note : piece.notes[lane]) unit = std::gcd(std::gcd(unit, note.begin), note.end);
        for (const auto& mark : piece.marks[lane]) unit = std::gcd(unit, mark.tick);
    }
    std::string out;
    for (const auto& line : piece.header) {
        const auto field = abc::trim(line).substr(0, 2);
        if (field == "M:") out += "M:" + piece.bars.front().meter;
        else if (field == "L:") out += "L:1/" + std::to_string(whole / unit);
        else out += line;
        out += '\n';
    }
    std::string meter = piece.bars.front().meter;
    std::string keys[2] = {piece.key, piece.key};
    auto section = piece.sections.begin();
    for (std::size_t first = 0; first < piece.bars.size();) {
        const auto& opening = piece.bars[first];
        for (; section != piece.sections.end() && section->tick <= opening.begin; ++section)
            out += "% " + section->text + '\n';
        // Up to four bars to a line, broken where a line has to come between.
        std::size_t last = first + 1;
        while (last < piece.bars.size() && last < first + 4) {
            const auto& bar = piece.bars[last];
            if (bar.meter != opening.meter || bar.keys[0] != opening.keys[0] || bar.keys[1] != opening.keys[1] ||
                (section != piece.sections.end() && section->tick <= bar.begin)) break;
            ++last;
        }
        for (int lane = 0; lane < 2; ++lane) {
            out += lane == 0 ? "V: Vocal\n" : "V: Ins\n";
            if (opening.meter != meter) out += "M:" + opening.meter + '\n';
            if (opening.keys[lane] != keys[lane]) out += "K:" + opening.keys[lane] + '\n';
            keys[lane] = opening.keys[lane];
            for (std::size_t i = first; i < last; ++i) {
                const auto& bar = piece.bars[i];
                abc::Segment segment;
                segment.begin = bar.begin;
                segment.end = bar.end;
                segment.bar_ends = {bar.end};
                for (const auto& mark : piece.marks[lane]) {
                    if (mark.tick < bar.begin || mark.tick >= bar.end) continue;
                    segment.marks.push_back(mark);
                    if (mark.text.rfind("[K:", 0) == 0)
                        keys[lane] = abc::trim(mark.text.substr(3, mark.text.size() - 4));
                }
                const auto note = abc::first_reaching(piece.notes[lane], bar.begin);
                const bool empty = segment.marks.empty() &&
                    (note == piece.notes[lane].size() || piece.notes[lane][note].begin >= bar.end);
                out += empty ? "Z" : abc::write_bars(segment, piece.notes[lane], unit, bar.keys[lane],
                                                     bar.meter == "6/8" ? whole * 3 / 8 : 0);
                out += '|';
            }
            out += '\n';
        }
        meter = opening.meter;
        first = last;
    }
    (void)abc::parse(out, max_bars);
    return out;
}

// The pitch class a bass player would take from a chord symbol or a key, or -1.
int bass_pitch_class(const std::string& text) {
    std::size_t length = 0;
    const int root = abc::root_pitch_class(text, length);
    const auto slash = text.find('/');
    if (root < 0 || slash == std::string::npos) return root;
    const int bass = abc::root_pitch_class(text.substr(slash + 1), length);
    return bass < 0 ? root : bass;
}

// Whether a bar already holds a backing part, perhaps for chords since changed.
bool is_backing(const std::vector<abc::Span>& notes, const Bar& bar, Tick eighth, int count,
                const std::vector<int>& groups) {
    auto note = abc::first_reaching(notes, bar.begin);
    for (int i = 0; i < count; ++i, ++note) {
        const Tick at = bar.begin + eighth * static_cast<Tick>(i);
        const int low = std::find(groups.begin(), groups.end(), i) != groups.end() ? 57 : 69;
        if (note >= notes.size() || notes[note].begin != at || notes[note].end != at + eighth ||
            notes[note].pitch < low || notes[note].pitch >= low + 12) return false;
    }
    return true;
}

// Replaces Ins with the backing, in every bar of `count` eighths. In a bar
// where Vocal rests, the Ins melody moves there so it is still heard; where
// both play, Vocal is the melody and the Ins line goes.
void add_backing(Piece& piece, Tick eighth, int count, const std::vector<int>& groups) {
    std::vector<std::pair<Tick, int>> roots;
    for (const auto& marks : piece.marks)
        for (const auto& mark : marks)
            if (mark.text.size() > 2 && mark.text.front() == '"')
                if (const int root = bass_pitch_class(mark.text.substr(1, mark.text.size() - 2)); root >= 0)
                    roots.emplace_back(mark.tick, root);
    std::stable_sort(roots.begin(), roots.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

    const auto vocal = piece.notes[0];
    const auto ins = std::move(piece.notes[1]);
    piece.notes[1].clear();
    for (const auto& bar : piece.bars) {
        const bool full = bar.end - bar.begin == eighth * static_cast<Tick>(count);
        const auto sung = abc::first_reaching(vocal, bar.begin);
        const bool rests = sung == vocal.size() || vocal[sung].begin >= bar.end;
        if (!full || (rests && !is_backing(ins, bar, eighth, count, groups))) {
            auto& lane = piece.notes[full ? 0 : 1];
            for (auto i = abc::first_reaching(ins, bar.begin); i < ins.size() && ins[i].begin < bar.end; ++i) {
                const abc::Span part{std::max(ins[i].begin, bar.begin), std::min(ins[i].end, bar.end), ins[i].pitch};
                // A note held over the barline stays one note.
                const auto held = std::find_if(lane.begin(), lane.end(), [&](const abc::Span& note) {
                    return ins[i].begin < bar.begin && note.end == bar.begin && note.pitch == part.pitch;
                });
                if (held != lane.end()) held->end = part.end;
                else lane.push_back(part);
            }
        }
        if (!full) continue;
        for (int i = 0; i < count; ++i) {
            const Tick at = bar.begin + eighth * static_cast<Tick>(i);
            int root = roots.empty() ? bass_pitch_class(bar.keys[0]) : roots.front().second;
            for (const auto& [tick, pitch_class] : roots) {
                if (tick > at) break;
                root = pitch_class;
            }
            // From A3 up to G#4.
            const int low = 57 + (std::max(root, 0) + 3) % 12;
            const bool strong = std::find(groups.begin(), groups.end(), i) != groups.end();
            piece.notes[1].push_back({at, at + eighth, strong ? low : low + 12});
        }
    }
    const auto earlier = [](const abc::Span& a, const abc::Span& b) { return a.begin < b.begin; };
    std::stable_sort(piece.notes[0].begin(), piece.notes[0].end(), earlier);
}

bool same_notes(const std::vector<abc::Span>& a, const std::vector<abc::Span>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const abc::Span& x, const abc::Span& y) {
        return x.begin == y.begin && x.end == y.end && x.pitch == y.pitch;
    });
}

} // namespace

// ACE Music plays a score marked M:7/8 in 4/4. It does play sevens when each
// bar is written as 4/4 and then 3/4 at twice the tempo, an eighth as a
// quarter, over a 2+2+3 backing part.
std::string rephrase_abc_7_8(const std::string& score) {
    auto piece = read_piece(score, max_bars / 2);
    bool already = piece.bars.size() % 2 == 0;
    for (std::size_t i = 0; i < piece.bars.size(); ++i)
        already = already && piece.bars[i].meter == (i % 2 ? "3/4" : "4/4");
    if (already) return score;

    constexpr Tick seven = whole * 7 / 8, three_beats = whole * 3 / 4, out_bar = whole * 7 / 4;
    const auto length = [&](std::size_t i) { return piece.bars[i].end - piece.bars[i].begin; };
    // A short opening bar is a pickup: it lands at the end of a full one.
    const bool pickup = piece.bars.size() > 1 && length(0) < seven;
    for (std::size_t i = pickup; i < piece.bars.size(); ++i)
        if (length(i) != whole && length(i) != seven)
            throw std::invalid_argument("use 4/4 or 7/8 bars, with an optional opening pickup");

    // Three beats keep their length, and the fourth is squeezed into an eighth.
    // Everything is then written twice as long.
    const auto place = [&](Tick tick) {
        std::size_t i = 0;
        const auto after = std::upper_bound(piece.bars.begin(), piece.bars.end(), tick,
                                            [](Tick at, const Bar& bar) { return at < bar.end; });
        if (after == piece.bars.end()) return out_bar * piece.bars.size();
        i = static_cast<std::size_t>(after - piece.bars.begin());
        const Tick from = pickup && i == 0 ? length(1) : length(i);
        const Tick at = from - length(i) + tick - piece.bars[i].begin;
        return out_bar * i + (from == seven || at <= three_beats ? 2 * at : three_beats + at);
    };
    for (int lane = 0; lane < 2; ++lane) {
        for (auto& note : piece.notes[lane]) note = {place(note.begin), place(note.end), note.pitch};
        for (auto& mark : piece.marks[lane]) mark.tick = place(mark.tick);
    }
    // The pickup's label belongs to the whole bar it now sits in.
    for (auto& section : piece.sections) section.tick = place(section.tick) / out_bar * out_bar;
    for (std::size_t i = 0; i < piece.bars.size(); ++i) {
        piece.bars[i].begin = out_bar * i;
        piece.bars[i].end = out_bar * (i + 1);
    }
    add_backing(piece, whole / 4, 7, {0, 2, 4});

    std::vector<Bar> halves;
    for (const auto& bar : piece.bars) {
        auto four = bar, three = bar;
        four.end = three.begin = bar.begin + whole;
        four.meter = "4/4";
        three.meter = "3/4";
        // A key changed inside the first half holds in the second.
        for (int lane = 0; lane < 2; ++lane)
            for (const auto& mark : piece.marks[lane])
                if (mark.tick >= four.begin && mark.tick < four.end && mark.text.rfind("[K:", 0) == 0)
                    three.keys[lane] = abc::trim(mark.text.substr(3, mark.text.size() - 4));
        halves.push_back(std::move(four));
        halves.push_back(std::move(three));
    }
    piece.bars = std::move(halves);
    return scale_abc_tempo(write_piece(piece), 2.0);
}

std::string backing_abc_6_8(const std::string& score) {
    auto piece = read_piece(score, max_bars);
    for (std::size_t i = 0; i < piece.bars.size(); ++i) {
        const bool pickup = i == 0 && piece.bars.size() > 1 && piece.bars[0].end < whole * 3 / 4;
        if (piece.bars[i].meter != "6/8" && !pickup)
            throw std::invalid_argument("use 6/8 bars, with an optional opening pickup; rephrase_6_8 makes them from 4/4");
    }
    const auto before = piece.notes[1];
    auto backed = piece;
    add_backing(backed, whole / 8, 6, {0, 3});
    return same_notes(before, backed.notes[1]) ? score : write_piece(backed);
}

} // namespace acemusic
